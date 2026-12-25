"""Kullanıcının stratejisinden (RSI30+hacim) her ölçüde iyi bir strateji arama. Seçim 2020-2023, kontrol 2024-25 ve 2026."""
import warnings; warnings.filterwarnings("ignore")
import itertools, sys
from motor import *
from numba import njit, prange

EV = (C.notna() & C.shift(60).notna() & ~pd.Series(C.columns.isin(["QNBTR", "QNBFK", "KENT", "KLNMA", "ISBTR"]), index=C.columns))
x = pd.Series(XU.to_numpy(), index=TARIH)
VA = V.rolling(20).mean(); VK = V / VA
s10, s20, s50, s200 = sma(10), sma(20), sma(50), sma(200)
R14, R2 = rsi(14), rsi(2)
std = C.rolling(20).std(ddof=0)
mom = C / C.shift(120) - 1
rs = mom.rank(axis=1, pct=True)
macd = ema(12) - ema(26); msig = macd.ewm(span=9, adjust=False).mean()


def tepe(n):
    return H.rolling(n, min_periods=n).max().shift()


GIRIS = {"senin": kes(R14, 30) & (V > VA)}
for n in (20, 55, 120, 250):
    for k in (1.0, 2.0):
        GIRIS[f"kirilim{n}_hacim{k:g}"] = (C > tepe(n)) & (C.shift() <= tepe(n).shift()) & (VK > k)
for e in (5, 10, 20):
    GIRIS[f"rsi2<{e}_sma200ustu"] = (R2 < e) & (C > s200)
for e in (40, 50):
    GIRIS[f"rsi{e}_yukari_trendde"] = kes(R14, e) & (s50 > s200) & (V > VA)
GIRIS["sma5x20_hacim"] = kes(sma(5), s20) & (V > VA)
GIRIS["sma20x50_hacim"] = kes(s20, s50) & (V > VA)
GIRIS["macd_kesisim_hacim"] = kes(macd, msig) & (V > VA)
GIRIS["bb_alt_geri_donus"] = kes(C, s20 - 2 * std) & (V > VA)
GIRIS["bb_ust_kirilim"] = kes(C, s20 + 2 * std) & (V > 1.5 * VA)
GIRIS["gucluhisse_sma20_donus"] = (rs > .8) & kes(C, s20) & (C > s200)
GIRIS["gucluhisse_geri_cekilme"] = (rs > .8) & (C < s10) & (C > s50) & (R > 0)
GIRIS["hacim_patlamasi"] = (VK > 3) & (R > .04) & (C > s50)


def gunluk(s):
    return pd.DataFrame(np.repeat(s.to_numpy(bool)[:, None], C.shape[1], 1), index=TARIH, columns=C.columns)


FILTRE = {"-": None, "endeks>sma50": gunluk(x > x.rolling(50).mean()), "endeks>sma200": gunluk(x > x.rolling(200).mean()),
          "endeks20g<0": gunluk(x < x.shift(20)), "guclu_hisse": rs > .7, "hisse>sma200": C > s200,
          "likit_yarisi": TL.rank(axis=1, pct=True) > .5}
PD_ = pano("close").ffill(); PD_ = PD_ / PD_.iloc[-1] * pd.read_csv("data/piyasa_degeri.csv").drop_duplicates("sembol").set_index("sembol").piyasa_degeri.reindex(C.columns)
ONCELIK = {"piyasa_degeri": PD_, "momentum": mom, "hacim_kati": VK, "rastgele": None}
# çıkış: (hedef ATR, stop ATR, iz süren ATR, süre, ortalama altı kapanış: 0/10/20/50)
CIKIS = [(tp, sl, 0, sr, 0) for tp in (2, 3, 4, 6) for sl in (1.5, 2, 3, 0) for sr in (0, 10, 20)] + \
        [(0, sl, iz, 0, 0) for sl in (1.5, 2, 3) for iz in (2, 3, 4, 6)] + \
        [(0, sl, 0, 0, m) for sl in (1.5, 2, 3, 0) for m in (10, 20, 50)] + \
        [(0, sl, 0, sr, 0) for sl in (2, 3, 0) for sr in (5, 10, 20, 40)] + [(tp, sl, 0, 0, 10) for tp in (3, 6) for sl in (2, 3)]
c, o, h, a = (np.ascontiguousarray(z.to_numpy(float)) for z in (C, O, H, ATR))
cf, tb, tv = np.ascontiguousarray(CF.to_numpy(float)), b2(TABAN), b2(TAVAN)
ALT = np.stack([np.zeros(c.shape, bool)] + [b2(C < s) for s in (s10, s20, s50)])
ALTNO = {0: 0, 10: 1, 20: 2, 50: 3}
T = len(C)


@njit(cache=False)
def portfoy(bas, aday, c, o, h, a, cf, tb, ALT, tp, sl, iz, sr, mn, t0, t1):
    nakit = np.array([.5, .5]); adet = np.zeros(2); hisse = np.array([-1, -1])
    alis = np.zeros(2); atr0 = np.zeros(2); zirve = np.zeros(2); gun = np.array([0, 0])
    egri = np.zeros(t1 - t0); g = np.zeros(4000); n = 0
    for t in range(t0, t1):
        cikan0 = -1; cikan1 = -1
        for k in range(2):
            j = hisse[k]
            if j < 0 or np.isnan(c[t, j]):
                continue
            p = -1.0
            if tp > 0 and h[t, j] >= alis[k] + tp * atr0[k]:
                p = max(o[t, j], alis[k] + tp * atr0[k])
            elif not tb[t, j]:
                v = c[t, j]
                zirve[k] = max(zirve[k], v)
                if ((sl > 0 and v <= alis[k] - sl * atr0[k]) or (iz > 0 and v <= zirve[k] - iz * a[t, j])
                        or (sr > 0 and t - gun[k] >= sr) or ALT[mn, t, j]):
                    p = v
            if p > 0:
                nakit[k] = adet[k] * p
                if n < 4000:
                    g[n] = p / alis[k] - 1; n += 1
                hisse[k] = -1
                if k == 0: cikan0 = j
                else: cikan1 = j
        for i in range(bas[t], bas[t + 1]):
            if hisse[0] >= 0 and hisse[1] >= 0:
                break
            j = aday[i]
            if j == cikan0 or j == cikan1 or j == hisse[0] or j == hisse[1]:
                continue
            k = 0 if hisse[0] < 0 else 1
            hisse[k] = j; alis[k] = c[t, j]; atr0[k] = a[t, j]; zirve[k] = c[t, j]; gun[k] = t
            adet[k] = nakit[k] / c[t, j]; nakit[k] = 0.0
        v = nakit[0] + nakit[1]
        for k in range(2):
            if hisse[k] >= 0:
                v += adet[k] * cf[t, hisse[k]]
        egri[t - t0] = v
    return egri, g[:n]


def liste(m, onc, tohum=0):
    t_, j_ = np.nonzero(m)
    if onc == "rastgele":
        key = np.random.default_rng(tohum).random(len(t_))
    else:
        key = -np.nan_to_num(ONCELIK[onc].to_numpy(float)[t_, j_])
    s = np.lexsort((key, t_))
    return np.searchsorted(t_[s], np.arange(T + 1)), j_[s]


DONEM = {"2020-23": (gun_no("2020-01-01"), gun_no("2024-01-01")), "2024-25": (gun_no("2024-01-01"), gun_no("2026-01-01")),
         "2026": (gun_no("2026-01-01"), T)}


def maske(gi, fi):
    m = GIRIS[gi] & EV
    if FILTRE[fi] is not None:
        m = m & FILTRE[fi]
    return b2(m) & ~tv


def olc(lst, cik, d):
    t0, t1 = DONEM[d]
    tp, sl, iz, sr, mn = cik
    e, g = portfoy(*lst, c, o, h, a, cf, tb, ALT, tp, sl, iz, sr, ALTNO[mn], t0, t1)
    yil = len(e) / 250
    dd = (e / np.maximum.accumulate(np.maximum(e, 1)) - 1).min()
    return ((e[-1] ** (1 / yil) - 1) * 100, dd * 100, len(g) / yil, (g > 0).mean() * 100 if len(g) else 0,
            (g <= -.15).mean() * 100 if len(g) else 0)


def ozet(gi, fi, onc, cik, d, tekrar=30):
    m = maske(gi, fi)
    if onc == "rastgele":
        return np.median([olc(liste(m, onc, k), cik, d) for k in range(tekrar)], axis=0)
    return np.array(olc(liste(m, onc), cik, d))


BAZ = ("senin", "-", "piyasa_degeri", (2, 3, 0, 0, 0))
