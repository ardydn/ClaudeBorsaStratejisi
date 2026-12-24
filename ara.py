"""2. aşama: evrimsel arama (2012-2023). Uygunluk = getiri/düşüş x XU100'ü geçtiği 2 yıllık blok oranı."""
import pickle
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from tarama import *

atr_o = ATR / CF
vo = V / V.rolling(20).mean().shift()
r14 = rsi(14)
FILTRE = {"yok": C > -np.inf, "hacim1.5": vo > 1.5, "hacim_dusuk": vo < 1, "rsi<70": r14 < 70, "rsi>50": r14 > 50,
          "yukari_gun": R > 0, "asagi_gun": R < 0, "zirveye_yakin": C > 0.9 * H.rolling(250, min_periods=100).max(),
          "dipten_uzak": C > 1.3 * L.rolling(250, min_periods=100).min(),
          "oynak": atr_o.rank(axis=1, pct=True) > 0.6, "sakin": atr_o.rank(axis=1, pct=True) < 0.4,
          "goreceli_guc": (CF / CF.shift(60)).gt(XU / XU.shift(60), axis=0),
          "sma100_yukseliyor": sma(100) > sma(100).shift(20), "taban_yok20": TABAN.rolling(20).sum() == 0,
          "gun_ici_guclu": (C - L) > 0.7 * (H - L)}
FILTRE = {k: b2(v) for k, v in FILTRE.items()}
XMAT = list(X)
# gen: giriş, filtre1, filtre2, trend, piyasa, çıkış, tp, sl, izleyen, süre, skor
GEN = [list(E), list(FILTRE), list(FILTRE), list(TREND), list(PIYASA), XMAT,
       [0, 1, 2, 3, 4, 6, 10], [0, 1.5, 2, 3, 4, 6], [0, 2, 3, 4, 5, 7], [0, 3, 5, 10, 15, 20, 30, 40, 60], list(SKOR)]
BLOK = [gun_no(f"{y}-01-01") for y in range(2012, 2025, 2)]
XUB = np.array([XU.iloc[b - 1] / XU.iloc[a - 1] - 1 for a, b in zip(BLOK, BLOK[1:])])


def kos(g, K=2, acilis=False, t0=T0, t1=T1):
    e, f1, f2_, tr, pz, x, tp, sl, iz, sure, sk = [GEN[i][v] for i, v in enumerate(g)]
    giris = E[e] & FILTRE[f1] & FILTRE[f2_] & TREND[tr]
    return sim(*FIYAT, giris, X[x], SKOR[sk], PIYASA[pz], K, tp, sl, iz, sure, acilis, t0, t1)


def degerlendir(g):
    egri, islem = kos(g)
    cagr, dd = ozet(egri, 0, T1 - T0)
    deger = np.array([egri[b - T0 - 1] if b > T0 else 1.0 for b in BLOK])
    br = deger[1:] / deger[:-1] - 1
    gecen = int((br > XUB).sum())
    uyg = cagr / max(-dd, 0.15) * (gecen / 6) ** 2
    if len(islem) < 150:
        uyg *= len(islem) / 150
    return uyg, cagr, dd, gecen, float(br.min()), len(islem)


if __name__ == "__main__":
    rng = np.random.default_rng(int(sys.argv[1]))
    df = pd.read_parquet("/tmp/tarama1.parquet")
    df["puan"] = np.minimum(df.egitim / -df.egitim_dd.clip(upper=-0.05), df.dogrulama / -df.dogrulama_dd.clip(upper=-0.05))
    top = df[(df.n_egitim >= 80)].nlargest(1500, "puan")

    def cevir(r):
        xad, tp, sl, iz, sure = CIK[r.cikis]
        ara_ = [r.giris, "yok", "yok", r.trend, r.piyasa, xad, tp, sl, iz, sure, r.skor]
        return tuple(GEN[i].index(v) for i, v in enumerate(ara_))

    def rastgele():
        return tuple(int(rng.integers(len(a))) for a in GEN)

    nufus = [cevir(r) for r in top.itertuples()] + [rastgele() for _ in range(1500)]
    gorulen = {}
    bitis = time.time() + 500
    with ThreadPoolExecutor(2) as havuz:
        while time.time() < bitis:
            yeni = [g for g in dict.fromkeys(nufus) if g not in gorulen]
            for g, s in zip(yeni, havuz.map(degerlendir, yeni)):
                gorulen[g] = s
            elit = sorted(gorulen, key=lambda g: -gorulen[g][0])
            elit = elit[:800]
            nufus = []
            while len(nufus) < 3000:
                a, b = (elit[int(rng.integers(len(elit)))] for _ in range(2))
                c = [a[i] if rng.random() < 0.5 else b[i] for i in range(len(GEN))]
                for i in range(len(GEN)):
                    if rng.random() < 0.12:
                        c[i] = int(rng.integers(len(GEN[i])))
                c = tuple(c)
                if c not in gorulen:
                    nufus.append(c)
    pickle.dump(gorulen, open(f"/tmp/evrim{sys.argv[1]}.pkl", "wb"))
    print(len(gorulen), "test edildi")
    for g in sorted(gorulen, key=lambda g: -gorulen[g][0])[:12]:
        print([GEN[i][v] for i, v in enumerate(g)], np.round(gorulen[g], 3).tolist())
