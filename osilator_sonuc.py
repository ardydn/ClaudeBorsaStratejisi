"""Her indikatör ailesinin 2012-23'teki en iyi stratejisi ve 2024-25 / 2026'da yaptığı."""
import pickle, numpy as np, pandas as pd
from osilator import *

tum = {**pickle.load(open("/tmp/osil1.pkl", "rb")), **pickle.load(open("/tmp/osil2.pkl", "rb"))}
D = [(T0, T1), (gun_no("2024-01-01"), gun_no("2026-01-01")), (gun_no("2026-01-01"), len(C))]


def olc(g, rast=False):
    idx = tuple(GEN[i].index(v) for i, v in enumerate(g))
    out = []
    for a, b in D:
        if not rast:
            egri, islem = ara.kos(idx, t0=a, t1=b)
            c, d = ozet(egri, 0, b - a)
            out.append((c * 100, d * 100, (islem[:, 3] > 0).mean() * 100))
        else:
            v = []
            for k in range(20):
                ara.SKOR["r"] = f2(pd.DataFrame(np.random.default_rng(k).random(C.shape), index=C.index, columns=C.columns))
                e, f1, f2_, tr, pz, x, tp, sl, iz, sure, sk = g
                egri, islem = sim(*FIYAT, E[e] & ara.FILTRE[f1] & ara.FILTRE[f2_] & TREND[tr], X[x], ara.SKOR["r"], PIYASA[pz], 2, tp, sl, iz, sure, False, a, b)
                v.append(ozet(egri, 0, b - a)[0] * 100)
            out.append(np.median(v))
    return out


sirali = sorted(tum, key=lambda g: -tum[g][0])
en = {}
for g in sirali:
    a = aile(g[0])
    if a not in en and tum[g][5] >= 150:
        en[a] = g
print("toplam denenen", len(tum), "| 2012-23 | 2024-25 | 2026 (yıllık,düşüş,kazanma%) | rastgele sıra yıllık: 24-25,26")
for a, g in sorted(en.items(), key=lambda kv: -tum[kv[1]][0]):
    r, q = olc(g), olc(g, True)
    print(f"{a:10s}", " | ".join(f"{x[0]:.0f},{x[1]:.0f},{x[2]:.0f}" for x in r), f"| r {q[1]:.0f},{q[2]:.0f} ::", list(g))
# üç dönemde de T4'ü geçen var mı (2012-23'ün en iyi 1500 adayı; her giriş+çıkıştan bir tane)
gorulen, aday = set(), []
for g in sirali:
    k = (g[0], g[5], g[10])
    if k not in gorulen and tum[g][5] >= 150:
        gorulen.add(k); aday.append(g)
    if len(aday) == 1500:
        break
T4R = [(122, -20), (35, -25), (36, -18)]
iyi = []
for g in aday:
    r = olc(g)
    if all(x[0] > y[0] and x[1] > y[1] for x, y in zip(r, T4R)):
        iyi.append((g, r))
print("\nüç dönemde de T4'ü getiri ve düşüşte geçen:", len(iyi), "/", len(aday))
for g, r in sorted(iyi, key=lambda t: -min(x[0] / -x[1] for x in t[1]))[:6]:
    q = olc(g, True)
    print(" | ".join(f"{x[0]:.0f},{x[1]:.0f},{x[2]:.0f}" for x in r), f"| r {q[0]:.0f},{q[1]:.0f},{q[2]:.0f} ::", list(g))
