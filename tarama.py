"""1. aşama: geniş tarama. Yalnızca 2012-2023 kullanılır; 2024+ kilitli."""
import itertools
import pickle
import time
from concurrent.futures import ThreadPoolExecutor

from motor import *

T0, TV, T1 = gun_no("2012-01-01"), gun_no("2021-01-01"), gun_no("2024-01-01")


def girisler():
    g = {}
    vo = V / V.rolling(20).mean().shift()
    for n in (5, 10, 20, 55, 100, 250):
        k = C > H.rolling(n).max().shift()
        g[f"kirilim{n}"] = k
        for h in (1.5, 3):
            g[f"kirilim{n}_hacim{h}"] = k & (vo > h)
    for a, b in ((5, 20), (10, 30), (10, 50), (20, 50), (20, 100), (50, 200), (18, 150)):
        g[f"sma_kesisim{a}_{b}"] = kes(sma(a), sma(b))
        g[f"ema_kesisim{a}_{b}"] = kes(ema(a), ema(b))
    for p, s in itertools.product((2, 7, 14), (10, 20, 30, 40)):
        g[f"rsi{p}_dipten{s}"] = kes(rsi(p), s)
    for p, s in itertools.product((7, 14), (50, 60, 70, 80)):
        g[f"rsi{p}_guc{s}"] = kes(rsi(p), s)
    for n, k in itertools.product((10, 20, 50), (1.5, 2, 2.5)):
        o, st = sma(n), C.rolling(n).std()
        g[f"bb_ust{n}_{k}"] = kes(C, o + k * st)
        g[f"bb_altdonus{n}_{k}"] = kes(C, o - k * st)
    for r, s in itertools.product((2, 3), (5, 15, 30)):
        g[f"gericekilme_rsi{r}<{s}"] = (rsi(r) < s) & (C > sma(100))
    for a, b, c in ((12, 26, 9), (5, 35, 5), (8, 17, 9)):
        m = ema(a) - ema(b)
        g[f"macd{a}_{b}_{c}"] = kes(m, m.ewm(span=c, adjust=False).mean())
    for y, h in itertools.product((0.03, 0.06), (2, 4)):
        g[f"hacim_patlamasi_{y}_{h}"] = (R > y) & (vo > h)
    for n in (20, 60, 120, 250):
        g[f"momentum{n}"] = C > C.shift(n)
    return g


def cikislar():
    """ad: (çıkış matrisi adı, tp_atr, sl_atr, iz_atr, azami_gün)"""
    c = {}
    for n in (5, 10, 20, 50):
        c[f"sma{n}_alti"] = (f"sma{n}", 0, 0, 0, 0)
    for n in (5, 10, 20):
        c[f"dip{n}_alti"] = (f"dip{n}", 0, 0, 0, 0)
    for k in (2, 3, 4, 5, 7):
        c[f"izleyen{k}atr"] = ("yok", 0, 0, k, 0)
    for n in (3, 5, 10, 20, 40, 60):
        c[f"sure{n}"] = ("yok", 0, 0, 0, n)
    for tp, sl, s in ((2, 0, 0), (2, 2, 0), (2, 3, 20), (3, 2, 20), (4, 2, 40), (6, 3, 60), (1, 3, 10)):
        c[f"kar{tp}_zarar{sl}_sure{s}"] = ("yok", tp, sl, 0, s)
    for ad in ("rsi70", "rsi2_90", "bbust"):
        c[ad] = (ad, 0, 0, 0, 40)
        c[ad + "_stop3"] = (ad, 0, 3, 0, 40)
    for n in (10, 20):
        c[f"sma{n}_veya_izleyen3"] = (f"sma{n}", 0, 0, 3, 0)
    return c


def cikis_matrisleri():
    x = {"yok": C > np.inf}
    for n in (5, 10, 20, 50):
        x[f"sma{n}"] = C < sma(n)
    for n in (5, 10, 20):
        x[f"dip{n}"] = C < L.rolling(n).min().shift()
    x["rsi70"] = rsi(14) > 70
    x["rsi2_90"] = rsi(2) > 90
    x["bbust"] = C > sma(20) + 2 * C.rolling(20).std()
    return {k: b2(v) for k, v in x.items()}


E = {k: b2(v) for k, v in girisler().items()}
X = cikis_matrisleri()
CIK = cikislar()
TREND = {"yok": np.ones(C.shape, bool), "sma50": b2(C > sma(50)), "sma200": b2(C > sma(200))}
PIYASA = {"yok": np.ones(len(C), bool)}
for n in (20, 50, 100, 200):
    PIYASA[f"xu{n}"] = (XU > XU.rolling(n).mean()).to_numpy()
oynak = R.rolling(20).std()
SKOR = {
    "mom20": f2((CF / CF.shift(20)).fillna(0)),
    "mom60": f2((CF / CF.shift(60)).fillna(0)),
    "mom120": f2((CF / CF.shift(120)).fillna(0)),
    "hacim": f2((V / V.rolling(20).mean().shift()).fillna(0)),
    "sakin": f2((-oynak).fillna(-9)),
    "sert_dusen": f2((-(CF / CF.shift(5))).fillna(-9)),
}


def calistir(kombi, K=2, acilis=False, t0=T0, t1=T1, giris=None):
    e, tr, pz, ck, sk = kombi
    xad, tp, sl, iz, sure = CIK[ck]
    g = (E[e] & TREND[tr]) if giris is None else giris
    return sim(*FIYAT, g, X[xad], SKOR[sk], PIYASA[pz], K, tp, sl, iz, sure, acilis, t0, t1)


def olc(kombi):
    egri, islem = calistir(kombi)
    a, ad = ozet(egri, 0, TV - T0)
    b, bd = ozet(egri, TV - T0, T1 - T0)
    n1 = int((islem[:, 2] < TV).sum())
    return (*kombi, a, ad, b, bd, n1, len(islem) - n1)


KOLON = ["giris", "trend", "piyasa", "cikis", "skor", "egitim", "egitim_dd", "dogrulama", "dogrulama_dd", "n_egitim", "n_dogrulama"]

if __name__ == "__main__":
    bas = time.time()
    hepsi = list(itertools.product(E, TREND, PIYASA, CIK, SKOR))
    print(len(E), "giriş,", len(CIK), "çıkış,", len(hepsi), "kombinasyon", flush=True)
    olc(hepsi[0])
    rng = np.random.default_rng(1)
    rng.shuffle(idx := np.arange(len(hepsi)))
    sonuc = []
    bitis = time.time() + 520
    with ThreadPoolExecutor(2) as havuz:
        for i in range(0, len(idx), 2000):
            sonuc += list(havuz.map(olc, [hepsi[j] for j in idx[i:i + 2000]]))
            if time.time() > bitis:
                break
    df = pd.DataFrame(sonuc, columns=KOLON)
    df.to_parquet("/tmp/tarama1.parquet")
    print(len(df), "test edildi", round(time.time() - bas), "sn")
    for ad, s, e in (("eğitim", T0, TV), ("doğrulama", TV, T1)):
        print("XU100", ad, round((XU.iloc[e - 1] / XU.iloc[s - 1]) ** (250 / (e - s)) - 1, 3))
    df["puan"] = np.minimum(df.egitim / -df.egitim_dd.clip(upper=-0.05), df.dogrulama / -df.dogrulama_dd.clip(upper=-0.05))
    f = df[(df.n_egitim >= 80) & (df.n_dogrulama >= 25)]
    pd.set_option("display.width", 250)
    print(f.sort_values("puan", ascending=False).head(25).round(3).to_string(index=False))
    print("medyan egitim/dogrulama", df.egitim.median().round(3), df.dogrulama.median().round(3))
