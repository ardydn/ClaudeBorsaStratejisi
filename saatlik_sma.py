"""1 saatlikte SMA kesişimi ızgarası. Seçim: 2025-09 .. 2026-04, sınama: 2026-05 .. son."""
import itertools
import numpy as np, pandas as pd
from numba import njit
exec(open("saatlik.py").read().split("def cikis(")[0])
E0 = ele[None, :] & ~tavan & ~np.isnan(ATR)
bas, ort = int(Z.searchsorted(pd.Timestamp("2025-09-01"))), int(Z.searchsorted(pd.Timestamp("2026-05-01")))
P = {}
for n in (3, 5, 8, 10, 20, 30, 50, 100, 200):
    P[n] = np.full(C.shape, np.nan)
VA = np.full(C.shape, np.nan)
for j, s in enumerate(S_):
    m = C[s].notna().to_numpy()
    if m.sum() < 60:
        continue
    k, v = C[s][m], V[s][m]
    for n in P:
        P[n][m, j] = k.rolling(n).mean()
    VA[m, j] = v / v.rolling(20).mean()
onceki = {n: pd.DataFrame(P[n]).ffill().shift().to_numpy() for n in P}
cf, lo_ = CF, None


@njit(cache=False)
def cikis(tg, hs, c, o, h, a, cf, tb, tp, sl, sure):
    T = c.shape[0]; n = len(tg); xg = np.zeros(n, np.int64); px = np.zeros(n)
    for i in range(n):
        t, j = tg[i], hs[i]; al = c[t, j]; at = a[t, j]; say = 0
        xg[i] = T; px[i] = cf[T - 1, j]
        for u in range(t + 1, T):
            if np.isnan(c[u, j]):
                continue
            say += 1
            if h[u, j] >= al + tp * at:
                xg[i] = u; px[i] = max(o[u, j], al + tp * at); break
            if not tb[u, j] and (c[u, j] <= al - sl * at or say >= sure):
                xg[i] = u; px[i] = c[u, j]; break
    return xg, px


def tekil(tg, hs, xg, ret):
    """hisse başına üst üste binmeyen işlemler (tg, hisseye göre sıralı olmalı)."""
    tut = np.zeros(len(tg), bool); son = {}
    for i, (t, j) in enumerate(zip(tg, hs)):
        if t > son.get(j, -1):
            tut[i] = True; son[j] = xg[i]
    return tut


sonuc = []
for (hz, yv), xu, hac in itertools.product([(a_, b_) for a_, b_ in itertools.product((3, 5, 8, 10, 20), (20, 30, 50, 100, 200)) if a_ < b_], (True, False), (1.0, 2.0)):
    E = (P[hz] > P[yv]) & (onceki[hz] <= onceki[yv]) & (VA > hac) & E0
    if xu:
        E = E & xu_ok[:, None]
    E[:bas] = False
    tg, hs = np.nonzero(E)
    for tp, sl, sure in itertools.product((2, 3, 4, 6), (1.5, 2, 3), (20, 45, 90, 180)):
        xg, px = cikis(tg, hs, c, o, h, ATR, CF, taban, tp, sl, sure)
        g = px / c[tg, hs] - 1
        t_ = tekil(tg, hs, xg, g)
        egit, sina = t_ & (tg < ort) & (xg < ort), t_ & (tg >= ort)
        sonuc.append((hz, yv, xu, hac, tp, sl, sure, g[egit].mean() * 100, g[sina].mean() * 100, (g[sina] > 0).mean() * 100, egit.sum(), sina.sum()))
r = pd.DataFrame(sonuc, columns="hizli yavas xu hacim hedef stop mum ilk ikinci kazanan n1 n2".split())
r = r[(r.n1 >= 200) & (r.n2 >= 200)]
print("denenen", len(r), "| ilk dönemde artıda %", round((r.ilk > 0).mean() * 100), "ikinci", round((r.ikinci > 0).mean() * 100),
      "| 0.3 maliyet üstü: ilk", int((r.ilk > .3).sum()), "ikinci", int((r.ikinci > .3).sum()), "ikisinde", int(((r.ilk > .3) & (r.ikinci > .3)).sum()))
print("ilk yarı ile ikinci yarı sırası ilişkisi:", round(r.ilk.rank().corr(r.ikinci.rank()), 2))
top = r.sort_values("ilk", ascending=False).head(50)
print("ilk yarının en iyi 50'si: ilk ort %.2f -> ikinci ort %.2f" % (top.ilk.mean(), top.ikinci.mean()))
print(top.head(8).round(2).to_string(index=False))
print("senin T2 (5/20, 3, 1.5, 20 mum):\n", r[(r.hizli == 5) & (r.yavas == 20) & r.xu & (r.hacim == 1) & (r.hedef == 3) & (r.stop == 1.5) & (r.mum == 20)].round(2).to_string(index=False))
