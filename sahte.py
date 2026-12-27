"""AlphaTrend-2: endeks kuralının biçimi sahte (kısa süren zararlı) işlemleri nasıl değiştiriyor?"""
import numpy as np, pandas as pd
import basabas as b, karsilastir as K
from motor import XU, TARIH

T, x, c, cf = b.T, XU.to_numpy(), b.c, b.cf
s50 = XU.rolling(50).mean().to_numpy()
ST, S50 = K.xu_yon == 1, x > s50


def bantli(alt, gun=1):
    """gun gün üst üste SMA50 üstünde kapanınca aç; gun gün üst üste SMA50*(1-alt) altında kapanınca kapat."""
    out, acik, u, a = np.zeros(T, bool), False, 0, 0
    for t in range(T):
        u = u + 1 if x[t] > s50[t] else 0
        a = a + 1 if x[t] < s50[t] * (1 - alt) else 0
        if not acik and u >= gun:
            acik = True
        elif acik and a >= gun:
            acik = False
        out[t] = acik
    return out


def kur(giris, cikis, ek=True, iz=3.0):
    yuk = K.alpha_yuk(.5)
    S = K.al_sinyali(yuk & giris[:, None])
    if ek:
        S = S & K.hacim & K.sma50ust
    memo = {}
    def ex(t, j):
        if (t, j) not in memo:
            z, son = c[t, j], (T, cf[T - 1, j])
            for u in range(t + 1, T):
                v = c[u, j]
                if np.isnan(v):
                    continue
                z = max(z, v)
                if not b.tb[u, j] and (not yuk[u, j] or v < z - iz * b.a[u, j] or (cikis is not None and not cikis[u])):
                    son = u, v
                    break
            memo[t, j] = son
        return memo[t, j]
    return S, ex


V = {
    "senin kodun (SuperTrend, ek şartsız)": (ST, ST, False),
    "ŞİMDİKİ AlphaTrend-2 (SMA50)": (S50, S50, True),
    "SuperTrend + hacim/SMA50 şartı": (ST, ST, True),
    "SMA50 al, endeks yüzünden SATMA": (S50, None, True),
    "SMA50 al, SuperTrend dönünce sat": (S50, ST, True),
    "SMA50, %2 altına inince sat": (bantli(.02), bantli(.02), True),
    "SMA50, %3 altına inince sat": (bantli(.03), bantli(.03), True),
    "SMA50, 3 gün üst üste teyit": (bantli(0, 3), bantli(0, 3), True),
}
for a0, a1 in ((2026, 2026), (2024, 2025), (2020, 2023), (2012, 2019)):
    t0, t1 = b.gun_no(f"{a0}-01-01"), (b.gun_no(f"{a1 + 1}-01-01") if a1 < 2026 else T)
    s = x[t0:t1]
    print(f"\n{a0}-{a1}  (XU100 100bin -> {s[-1] / s[0] * 100:.0f}; SMA50 aşağı kesişi {int((S50[t0 + 1:t1] < S50[t0:t1 - 1]).sum())}, SuperTrend dönüşü {int((ST[t0 + 1:t1] < ST[t0:t1 - 1]).sum())})")
    for ad, (g, ck, ek) in V.items():
        S, ex = kur(g, ck, ek)
        r, sure = [], []
        for j in np.flatnonzero(S[t0:t1].any(0)):
            son = -1
            for t in np.flatnonzero(S[t0:t1, j]) + t0:
                if t > son:
                    son, px = ex(t, j)
                    r.append(px / c[t, j] - 1); sure.append(min(son, T - 1) - t)
        r, sure = np.array(r), np.array(sure)
        sahte = (r <= 0) & (sure <= 10)
        o = K.olc(S, ex, a0, a1)
        print(f"  {ad:38s} işlem {len(r):5d} sahte {sahte.sum():5d} (%{sahte.mean() * 100:.0f}) kazanan {(r > 0).mean() * 10:.1f}/10 ort {r.mean() * 100:+.1f}% | 100bin->{o['para']:.0f} (kötü {o['kotu']:.0f}, iyi {o['iyi']:.0f}) düşüş {o['dusus']:.0f}%", flush=True)
