"""Üç strateji, aynı kurallarla: o günün en likit 100 hissesi, alış-satış kapanışta, iki kasa."""
import itertools
import numpy as np, pandas as pd
import basabas as b, motor
from motor import C, O, H, L, V, XU, SEMBOL, TARIH, EVREN

exec(open("alpha.py").read().split("xu_yon = supertrend_yon")[0].split("xr = motor.d")[0])  # c,o,h,l,v,a14,T,ele
src = open("alpha.py").read()
exec(src[src.index("xr = motor.d"):src.index("def islemler")])  # xu_yon, durum()

T = b.T
c, cf, a, tb, tv = b.c, b.cf, b.a, b.tb, b.tv
evren = EVREN.to_numpy() & (V > 0).to_numpy() & ~np.isin(SEMBOL, ele)[None, :]
x = XU.to_numpy()
xu50ust = x > XU.rolling(50).mean().to_numpy()
va = V.rolling(20, min_periods=20).mean()
hacim = (V > va).to_numpy()
sma50ust = (C > C.rolling(50).mean()).to_numpy()
mom = (C / C.shift(120) - 1).fillna(-9).to_numpy()
ATRP = a / c

YUK = {}
def alpha_yuk(carpan):
    if carpan not in YUK:
        m = np.zeros(c.shape, bool)
        for j in range(c.shape[1]):
            i, yuk = durum(j, carpan)
            if yuk is not None:
                m[i, j] = yuk
                # işlem olmayan günlerde durum korunur
                m[:, j] = pd.Series(np.where(np.isin(np.arange(T), i), m[:, j], np.nan)).ffill().fillna(0).to_numpy(bool)
        YUK[carpan] = m
    return YUK[carpan]


def al_sinyali(tut):
    e = tut.copy()
    e[1:] &= ~tut[:-1]
    e[0] = False
    return e & evren & ~tv & ~np.isnan(a)


def sabit(ad, piyasa_cik=False):
    S = b.SIG[ad] & evren & ~tv & ~np.isnan(a)
    memo = {}
    def ex(t, j):
        if (t, j) not in memo:
            son, px = b.cikis(t, j, b.AYAR[ad], 0, "-")
            if piyasa_cik:
                for u in range(t + 1, min(son, T)):
                    if not xu50ust[u] and not np.isnan(c[u, j]) and not tb[u, j]:
                        son, px = u, c[u, j]
                        break
            memo[t, j] = son, px
        return memo[t, j]
    return S, ex


def alpha(carpan=.5, filtre="st", iz=3.0, ek="yok", tp=0, piyasa_cik=False):
    tut = alpha_yuk(carpan)
    if filtre == "st":
        tut = tut & (xu_yon == 1)[:, None]
    elif filtre == "sma50":
        tut = tut & xu50ust[:, None]
    S = al_sinyali(tut)
    if "hacim" in ek:
        S = S & hacim
    if "sma50" in ek:
        S = S & sma50ust
    if "sakin" in ek:
        S = S & (ATRP < .054)
    memo = {}
    def ex(t, j):
        if (t, j) in memo:
            return memo[t, j]
        al, at, zirve = c[t, j], a[t, j], c[t, j]
        son = T, cf[T - 1, j]
        for u in range(t + 1, T):
            v = c[u, j]
            if np.isnan(v):
                continue
            if tp and b.h[u, j] >= al + tp * at:
                son = u, max(b.o[u, j], al + tp * at); break
            zirve = max(zirve, v)
            if not tb[u, j] and (not tut[u, j] or v < zirve - iz * a[u, j] or (piyasa_cik and not xu50ust[u])):
                son = u, v; break
        memo[t, j] = son
        return son
    return S, ex


def portfoy(S, ex, puan, t0, t1):
    nakit, poz, egri, n = [.5, .5], [None, None], [], 0
    for t in range(t0, t1):
        satilan = set()
        for k in range(2):
            if poz[k] and poz[k][1] == t:
                nakit[k] = poz[k][2] * poz[k][3]; satilan.add(poz[k][0]); poz[k] = None
        if None in poz:
            ad = np.flatnonzero(S[t])
            for j in ad[np.argsort(-puan[t, ad])]:
                if None not in poz:
                    break
                if j in satilan or any(p and p[0] == j for p in poz):
                    continue
                k = poz.index(None)
                son, px = ex(t, j)
                poz[k] = (j, son, nakit[k] / c[t, j], px); nakit[k] = 0; n += 1
        egri.append(sum(nakit) + sum(p[2] * cf[t, p[0]] for p in poz if p))
    e = np.array(egri)
    return e[-1], (e / np.maximum.accumulate(np.maximum(e, 1)) - 1).min(), n


rng = np.random.default_rng(0)
SIRA = [rng.random(c.shape) for _ in range(30)]


def olc(S, ex, a0, a1, nsira=30):
    t0, t1 = b.gun_no(f"{a0}-01-01"), (b.gun_no(f"{a1 + 1}-01-01") if a1 < 2026 else T)
    g, sure = [], []
    for j in np.flatnonzero(S[t0:t1].any(0)):
        son = -1
        for t in np.flatnonzero(S[t0:t1, j]) + t0:
            if t > son:
                son, px = ex(t, j)
                g.append(px / c[t, j] - 1); sure.append(min(son, T - 1) - t)
    g = np.array(g)
    p = np.array([portfoy(S, ex, q, t0, t1) for q in SIRA[:nsira]])
    return {"sinyal": len(g), "kazanan": (g > 0).mean() * 10, "ort": g.mean() * 100, "buyuk": (g <= -.15).mean() * 100,
            "sure": np.median(sure), "para": np.median(p[:, 0]) * 100, "kotu": np.percentile(p[:, 0], 10) * 100,
            "iyi": np.percentile(p[:, 0], 90) * 100, "dusus": np.median(p[:, 1]) * 100, "alinan": np.median(p[:, 2])}


def yaz(ad, S, ex, donemler=((2020, 2026), (2020, 2023), (2024, 2026), (2015, 2019))):
    for a0, a1 in donemler:
        r = olc(S, ex, a0, a1)
        print(f"{ad:34s}{a0}-{a1 % 100}: sinyal {r['sinyal']:5d} alınan {r['alinan']:4.0f} | 10'da kazanan {r['kazanan']:.1f} | ort {r['ort']:+.1f}% | 100 işlemde büyük kayıp {r['buyuk']:.0f} | "
              f"süre {r['sure']:.0f} | 100bin -> {r['para']:.0f}bin (kötü {r['kotu']:.0f}, iyi {r['iyi']:.0f}) | en büyük düşüş {r['dusus']:.0f}%", flush=True)


def main():
    yaz("T2", *sabit("T2"))
    yaz("T2 + endeks çıkışı", *sabit("T2", True))
    yaz("RSI", *sabit("RSI30"))
    yaz("AlphaTrend (senin kodun)", *alpha())
    for a0, a1 in ((2020, 2026), (2020, 2023), (2024, 2026), (2015, 2019)):
        s = x[(TARIH.year >= a0) & (TARIH.year <= a1)]
        print(f"XU100 {a0}-{a1}: 100bin -> {s[-1] / s[0] * 100:.0f}bin, en büyük düşüş {(s / np.maximum.accumulate(s) - 1).min() * 100:.0f}%")

    # AlphaTrend ayarları: 2020-23'te seç, diğer dönemlerde sına
    print("\nAlphaTrend ızgarası")
    sonuc = []
    for p in itertools.product((.5, 1.0, 1.5, 2.0), ("st", "sma50", "yok"), (2.0, 3.0, 4.0), ("yok", "hacim", "sakin", "hacim+sma50"), (0, 3, 6), (False, True)):
        S, ex = alpha(*p)
        r = olc(S, ex, 2020, 2023, nsira=8)
        sonuc.append((r["para"] / 100 ** 1 * (1 + r["dusus"] / 100), p, r))
    sonuc.sort(key=lambda z: -z[0])
    print("denenen:", len(sonuc))
    for _, p, r in sonuc[:6]:
        print("\nayar (çarpan, filtre, iz, ek, hedef, endeks çıkışı):", p)
        yaz("aday", *alpha(*p))


if __name__ == "__main__":
    main()
