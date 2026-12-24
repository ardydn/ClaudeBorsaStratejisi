"""RSI30 girişi sabit; filtre ve çıkış taraması + yıl yıl ileri yürüyen (walk-forward) seçim."""
import itertools
import pickle

from varyant import *

BAS = gun_no("2012-01-01")
YIL = list(range(2012, 2027))
SINIR = np.array([gun_no(f"{y}-01-01") for y in YIL] + [len(C)])
L_ = f(L)
ust = f((sma(20) + 2 * C.rolling(20).std(ddof=0)).shift())
orta = f(sma(20).shift())
va = V.rolling(20).mean()
puan = f((V / va).fillna(0))
rs = rsi(14)
s200 = sma(200)
HACIM = {"yeşil+hacim": (C >= O) & (V > va), "hacim": V > va, "şartsız": C > 0, "yeşil+1.5x": (C >= O) & (V > 1.5 * va)}
TREND = {"yok": C > 0, "fiyat>SMA200": C > s200, "SMA200 yükseliyor": s200 > s200.shift(20)}
atr_o = (ATR / CF).rank(axis=1, pct=True)
HABER = {"yok": C > 0, "son 20 günde taban yok": TABAN.rolling(20).sum() == 0,
         "son 10 günde -%7'lik gün yok": (R < -0.07).rolling(10).sum() == 0, "oynaklığı düşük yarı": atr_o < 0.5}
PIYASA = {"yok": np.ones(len(C), bool), "XU100>SMA50": (XU > XU.rolling(50).mean()).to_numpy(),
          "XU100>SMA200": (XU > XU.rolling(200).mean()).to_numpy()}
HEDEF = {"min(1.5ATR,BB üst)": (1.5, 1), "min(2ATR,BB üst)": (2, 1), "min(3ATR,BB üst)": (3, 1), "BB üst": (0, 1),
         "2 ATR": (2, 0), "3 ATR": (3, 0), "BB orta": (0, 2)}
STOP = {"yok": (0, 0, 0)}
for ad, tur, d_ in (("%6", 1, .06), ("%8", 1, .08), ("%12", 1, .12), ("%15", 1, .15), ("1.5 ATR", 2, 1.5), ("2 ATR", 2, 2), ("3 ATR", 2, 3)):
    STOP[ad + " kapanış"] = (tur, d_, 0)
    STOP[ad + " gün içi"] = (tur, d_, 1)
SURE = {"yok": 0, "10 gün": 10, "20 gün": 20, "40 gün": 40}


def liste(E):
    """Gün gün aday listesi, hacim oranına göre sıralı."""
    t, j = np.nonzero(E)
    s = np.lexsort((-puan[t, j], t))
    return np.searchsorted(t[s], np.arange(len(C) + 1)), j[s]


@njit(cache=False, nogil=True)
def sim(C, CF, O, H, L, ATR, TABAN, TAVAN, UST, ORTA, bas, aday, M, katr, bb, stur, sdeg, sici, sure):
    T = C.shape[0]
    egri = np.zeros(T - BAS)
    poz = np.full(2, -1)
    adet = np.zeros(2); alis = np.zeros(2); hed = np.zeros(2); stp = np.zeros(2)
    gun = np.zeros(2, np.int64)
    bekle = np.zeros(2, np.bool_)
    nakit = 1.0
    n = 0; kazanan = 0; enkotu = 0.0; dolu = 0.0
    for t in range(BAS, T):
        satilan = -1
        for k in range(2):
            j = poz[k]
            if j < 0 or t == gun[k] or np.isnan(C[t, j]):
                continue
            tp = hed[k] if katr > 0 else 1e18
            if bb == 1 and UST[t, j] < tp:
                tp = UST[t, j]
            if bb == 2 and ORTA[t, j] > alis[k]:
                tp = ORTA[t, j]
            fiyat = -1.0
            if sici and stp[k] > 0 and L[t, j] <= stp[k] and not TABAN[t, j]:
                fiyat = min(O[t, j], stp[k])
            elif H[t, j] >= tp:
                fiyat = max(O[t, j], tp)
            else:
                if (stp[k] > 0 and C[t, j] <= stp[k]) or (sure > 0 and t - gun[k] >= sure):
                    bekle[k] = True
                if bekle[k] and not TABAN[t, j]:
                    fiyat = C[t, j]
            if fiyat > 0:
                r = fiyat / alis[k] - 1
                nakit += adet[k] * fiyat
                n += 1
                if r > 0:
                    kazanan += 1
                if r < enkotu:
                    enkotu = r
                poz[k] = -1
                satilan = j
        if M[t]:
            for i in range(bas[t], bas[t + 1]):
                j = aday[i]
                k = 0 if poz[0] < 0 else (1 if poz[1] < 0 else -1)
                if k < 0:
                    break
                if j == poz[0] or j == poz[1] or j == satilan or TAVAN[t, j] or np.isnan(C[t, j]):
                    continue
                ozk = nakit
                for m in range(2):
                    if poz[m] >= 0:
                        ozk += adet[m] * CF[t, poz[m]]
                tutar = min(nakit, ozk / 2)
                if tutar <= 1e-12:
                    break
                p = C[t, j]
                poz[k] = j; adet[k] = tutar / p; alis[k] = p; gun[k] = t; bekle[k] = False
                hed[k] = p + katr * ATR[t, j]
                stp[k] = 0.0
                if stur == 1:
                    stp[k] = p * (1 - sdeg)
                elif stur == 2:
                    stp[k] = p - sdeg * ATR[t, j]
                nakit -= tutar
        v = nakit
        for k in range(2):
            if poz[k] >= 0:
                v += adet[k] * CF[t, poz[k]]
                dolu += (v - nakit) * 0
        for k in range(2):
            if poz[k] >= 0:
                dolu += 0.5
        egri[t - BAS] = v
    return egri, n, kazanan, enkotu, dolu / (T - BAS)


if __name__ == "__main__":
    from concurrent.futures import ThreadPoolExecutor
    import time

    FIY = (c, cf, o, h, L_, atr, taban, tavan, ust, orta)
    FIY = tuple(np.ascontiguousarray(a) for a in FIY)
    girisler = {}
    for sev in (25, 30, 35):
        temel_ = kes(rs, sev) & EVREN
        for (a, x), (b, y), (d_, z) in itertools.product(HACIM.items(), TREND.items(), HABER.items()):
            girisler[(sev, a, b, d_)] = liste((temel_ & x & y & z).to_numpy(bool))
    kombi = list(itertools.product(girisler, PIYASA, HEDEF, STOP, SURE))
    print(len(kombi), "kombinasyon", flush=True)
    ix = SINIR - BAS

    def olc(k):
        g, pz, hd, st, sr = k
        e, n, kaz, kotu, dolu = sim(*FIY, *girisler[g], PIYASA[pz], *HEDEF[hd], *STOP[st], SURE[sr])
        v = np.r_[1.0, e]
        yillik = v[ix[1:]] / v[ix[:-1]] - 1
        dd = np.array([(v[a:b + 1] / np.maximum.accumulate(v[a:b + 1]) - 1).min() for a, b in zip(ix[:-1], ix[1:])])
        return yillik, dd, n, kaz, kotu, dolu

    bas_ = time.time()
    olc(kombi[0])
    Y = np.zeros((len(kombi), len(YIL)), np.float32)
    D = np.zeros_like(Y)
    B = np.zeros((len(kombi), 4), np.float32)
    biten = np.zeros(len(kombi), bool)
    with ThreadPoolExecutor(2) as havuz:
        sira = np.random.default_rng(0).permutation(len(kombi))
        for s in range(0, len(sira), 5000):
            parca = sira[s:s + 5000]
            for i, sonuc in zip(parca, havuz.map(olc, [kombi[i] for i in parca])):
                Y[i], D[i], B[i] = sonuc[0], sonuc[1], sonuc[2:]
                biten[i] = True
            if time.time() - bas_ > 500:
                break
    np.savez("/tmp/rsi_opt.npz", Y=Y[biten], D=D[biten], B=B[biten], i=np.flatnonzero(biten))
    pickle.dump(kombi, open("/tmp/rsi_kombi.pkl", "wb"))
    print(int(biten.sum()), "test edildi", round(time.time() - bas_), "sn")
