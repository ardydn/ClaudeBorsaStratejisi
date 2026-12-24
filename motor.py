"""Veri hazırlığı, göstergeler ve test motoru. Sinyal kapanışta, işlem kapanışta (ya da ertesi açılışta)."""
import numpy as np
import pandas as pd
from numba import njit, prange

d = pd.read_parquet("data/gunluk.parquet")
x = d[d.sembol == "XU100"].set_index("tarih").sort_index()
x = x[x.index >= "2009-01-01"]
TARIH = x.index
XU = x.close.astype(float)


def pano(alan):
    p = d[d.sembol != "XU100"].pivot(index="tarih", columns="sembol", values=alan)
    return p.reindex(TARIH).astype(float)


C, O, H, L, V = (pano(a) for a in ["close", "open", "high", "low", "volume"])
SEMBOL = list(C.columns)
# Düzeltilmemiş sermaye artırımı vb.: günlük %25'i aşan hareket nötrlenir
oran = C / C.ffill().shift()
kat = oran.where((oran - 1).abs() > 0.25, 1.0).fillna(1.0)
carpan = kat[::-1].cumprod()[::-1].shift(-1).fillna(1.0)
C, O, H, L = C * carpan, O * carpan, H * carpan, L * carpan
V = V / carpan
CF = C.ffill()
R = CF / CF.shift() - 1
TABAN = (R <= -0.093) & (C <= L * 1.001)
TAVAN = (R >= 0.093) & (C >= H * 0.999)
# Evren: önceki 60 günün medyan TL hacmine göre ilk 100
TL = (C * V).rolling(60, min_periods=40).median().shift()
EVREN = (TL.rank(axis=1, ascending=False) <= 100) & C.notna()
tr = np.maximum(H - L, np.maximum((H - CF.shift()).abs(), (L - CF.shift()).abs()))
ATR = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()


def sma(n):
    return C.rolling(n, min_periods=n).mean()


def ema(n):
    return C.ewm(span=n, adjust=False, min_periods=n).mean()


def rsi(n):
    f = C.diff()
    a = f.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    b = (-f.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + a / b)


def kes(a, b):
    """a, b'yi yukarı keser."""
    onceki_b = b.shift() if isinstance(b, pd.DataFrame) else b
    return (a > b) & (a.shift() <= onceki_b)


def b2(df):
    return np.ascontiguousarray(df.fillna(False).to_numpy(bool))


def f2(df):
    return np.ascontiguousarray(df.to_numpy(np.float64))


FIYAT = (f2(C), f2(CF), f2(O), f2(H), f2(ATR), b2(TABAN), b2(TAVAN), b2(EVREN))


@njit(cache=False, nogil=True)
def sim(C, CF, O, H, ATR, TABAN, TAVAN, EVREN, E, X, S, M, K, tp, sl, iz, sure, acilis, t0, t1):
    T, N = C.shape
    egri = np.zeros(t1 - t0)
    islem = np.zeros((6000, 4))  # hisse, giriş günü, çıkış günü, getiri
    ni = 0
    nakit = 1.0
    hisse = np.full(K, -1)
    adet = np.zeros(K)
    alis = np.zeros(K)
    atr0 = np.zeros(K)
    tepe = np.zeros(K)
    gun = np.zeros(K, np.int64)
    bekle = np.zeros(K, np.bool_)
    satilan = np.full(N, -1)
    for t in range(t0, t1):
        sg = t - 1 if acilis else t  # sinyal günü
        for k in range(K):
            j = hisse[k]
            if j < 0 or np.isnan(C[t, j]):
                continue
            fiyat = -1.0
            if tp > 0 and H[t, j] >= alis[k] + tp * atr0[k]:
                fiyat = max(O[t, j], alis[k] + tp * atr0[k])
            else:
                if sg > gun[k] or (acilis and sg >= gun[k]):
                    c = C[sg, j]
                    if not np.isnan(c):
                        if c > tepe[k]:
                            tepe[k] = c
                        if (X[sg, j] or (sl > 0 and c <= alis[k] - sl * atr0[k])
                                or (iz > 0 and c <= tepe[k] - iz * ATR[sg, j])
                                or (sure > 0 and sg - gun[k] >= sure)):
                            bekle[k] = True
                if bekle[k]:
                    if acilis:
                        if not O[t, j] <= CF[t - 1, j] * 0.907:
                            fiyat = O[t, j]
                    elif not TABAN[t, j]:
                        fiyat = C[t, j]
            if fiyat > 0:
                nakit += adet[k] * fiyat
                if ni < 6000:
                    islem[ni, 0] = j
                    islem[ni, 1] = gun[k]
                    islem[ni, 2] = t
                    islem[ni, 3] = fiyat / alis[k] - 1
                    ni += 1
                hisse[k] = -1
                satilan[j] = t
        if M[sg]:
            for k in range(K):
                if hisse[k] >= 0:
                    continue
                en, puan = -1, -1e18
                for j in range(N):
                    if not E[sg, j] or not EVREN[sg, j] or satilan[j] == t:
                        continue
                    if acilis:
                        if np.isnan(O[t, j]) or O[t, j] >= CF[t - 1, j] * 1.093:
                            continue
                    elif np.isnan(C[t, j]) or TAVAN[t, j]:
                        continue
                    if S[sg, j] > puan:
                        var = False
                        for m in range(K):
                            if hisse[m] == j:
                                var = True
                        if not var:
                            en, puan = j, S[sg, j]
                if en < 0:
                    break
                ozkaynak = nakit
                for m in range(K):
                    if hisse[m] >= 0:
                        ozkaynak += adet[m] * CF[t, hisse[m]]
                tutar = min(nakit, ozkaynak / K)
                if tutar <= 1e-12:
                    break
                p = O[t, en] if acilis else C[t, en]
                hisse[k] = en
                adet[k] = tutar / p
                alis[k] = p
                atr0[k] = ATR[sg, en]
                tepe[k] = p
                gun[k] = t
                bekle[k] = False
                nakit -= tutar
        v = nakit
        for k in range(K):
            if hisse[k] >= 0:
                v += adet[k] * CF[t, hisse[k]]
        egri[t - t0] = v
    return egri, islem[:ni]


def gun_no(tarih):
    return int(TARIH.searchsorted(pd.Timestamp(tarih)))


def ozet(egri, bas, son):
    """[bas, son) gün aralığı (eğri indeksleri) için yıllık getiri ve en büyük düşüş."""
    e = egri[bas:son]
    ilk = egri[bas - 1] if bas > 0 else 1.0
    yil = len(e) / 250
    cagr = (e[-1] / ilk) ** (1 / yil) - 1
    tepe = np.maximum.accumulate(np.maximum(e, ilk))
    return cagr, (e / tepe - 1).min()
