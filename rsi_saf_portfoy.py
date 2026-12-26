"""rsi_saf.py'nin öne çıkan iki adayı + şartsız RSI30: işlem istatistiği ve portföy (K kasa, rastgele seçim)."""
import numpy as np, pandas as pd
exec(open("rsi_saf.py").read().split("c, cf, o, h, a, tb, rv = ")[0])
c, cf, o, h, a, tb = (x.to_numpy() for x in (C, CF, O, H, ATR, TABAN))
T = len(C)
ADAY = {"şartsız RSI30 (2ATR, 40g)": ([], 2, 40),
        "A: 30 altında ≥5 gün + haftalık RSI<35 + XU<SMA50 (3ATR, 60g)": (["30 altında ≥5 gün", "haftalık RSI<35", "XU<SMA50"], 3, 60),
        "B: zirveden >%40 uzak + sığ + XU RSI<40 (6ATR, 60g)": (["zirveden >%40 uzak", "sığ %30", "XU RSI<40"], 6, 60)}


def cikis(t, j, tp, sure, al, gecikme):
    at = a[t, j]
    for u in range(t + 1 + gecikme, T):
        if np.isnan(c[u, j]):
            continue
        if h[u, j] >= al + tp * at:
            return u, max(o[u, j], al + tp * at)
        if u - t >= sure and not tb[u, j]:
            return u, c[u, j]
    return T, cf[T - 1, j]


def portfoy(E, tp, sure, K, t0, t1, tohum, gecikme=0, mal=0.0):
    rng = np.random.default_rng(tohum)
    nakit, poz, egri = [1 / K] * K, [None] * K, []
    for t in range(t0, t1):
        sat = set()
        for k in range(K):
            if poz[k] and poz[k][1] == t:
                nakit[k] = poz[k][2] * poz[k][3] * (1 - mal); sat.add(poz[k][0]); poz[k] = None
        sg = t - gecikme
        if None in poz:
            ad = np.flatnonzero(E[sg])
            rng.shuffle(ad)
            for j in ad:
                if None not in poz:
                    break
                al = (o if gecikme else c)[t, j]
                if np.isnan(al) or j in sat or any(p and p[0] == j for p in poz):
                    continue
                k = poz.index(None)
                u, px = cikis(sg, j, tp, sure, al, gecikme)
                poz[k] = (j, u, nakit[k] / al, px); nakit[k] = 0
        egri.append(sum(nakit) + sum(p[2] * cf[t, p[0]] for p in poz if p))
    e = np.array(egri)
    return (e[-1] ** (250 / len(e)) - 1) * 100, (e / np.maximum.accumulate(np.maximum(e, 1)) - 1).min() * 100


yil = lambda y: gun_no(f"{y}-01-01")
DON = [("2012-23", yil(2012), yil(2024)), ("2024-25", yil(2024), yil(2026)), ("2026", yil(2026), T)]
for ad, (s, tp, sure) in ADAY.items():
    E = sig.to_numpy(bool) & ~np.isnan(a)
    for k in s:
        E &= SART[k].to_numpy(bool)
    print("\n" + ad)
    for n, x, y in DON:
        tg, hs = np.nonzero(E[x:y]); g, sr = [], []
        for t, j in zip(tg + x, hs):
            u, px = cikis(t, j, tp, sure, c[t, j], 0); g.append(px / c[t, j] - 1); sr.append(u - t)
        g = np.array(g)
        print(f"  {n}: işlem başı %{g.mean() * 100:.1f}, kazanan %{(g > 0).mean() * 100:.0f}, en kötü %5'lik %{np.percentile(g, 5) * 100:.0f}, ort. {np.mean(sr):.0f} gün, adet {len(g)}, farklı gün {len(set(tg))}")
    for et, kw, K in (("2 kasa", {}, 2), ("2 kasa, ertesi açılış + %0.4", dict(gecikme=1, mal=.004), 2), ("5 kasa", {}, 5), ("10 kasa", {}, 10)):
        out = []
        for n, x, y in DON:
            v = np.array([portfoy(E, tp, sure, K, x, y, k, **kw) for k in range(20)])
            out.append(f"{n}: {np.median(v[:, 0]):.0f},{np.median(v[:, 1]):.0f} (kötü şans {np.percentile(v[:, 0], 10):.0f})")
        print(f"  {et:28s}", " | ".join(out))
for n, x, y in DON:
    print("XU100", n, round(((XU.iloc[y - 1] / XU.iloc[x - 1]) ** (250 / (y - x)) - 1) * 100), "| eşit ağırlıklı piyasa", end=" ")
    ew = (1 + (CF / CF.shift() - 1).where(evren).clip(-.25, .25).mean(axis=1).fillna(0).iloc[x:y]).prod()
    print(round((ew ** (250 / (y - x)) - 1) * 100))
