"""Kıvanç Özbilgiç'in kodladığı indikatörler: SuperTrend, AlphaTrend, MOST, OTT, TOTT, SOTT, HOTT-LOTT, PMax.
Seçim 2012-23; kontrol 2024-25 ve 2026. Filtre/çıkışlarda SMA-EMA yok. Evren: 5 hisse hariç tümü."""
import itertools, time, warnings; warnings.filterwarnings("ignore")
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
import motor
from motor import C, CF, O, H, L, V, XU, sim, b2, f2, ozet, gun_no, rsi

motor.EVREN = C.notna() & C.shift(60).notna() & ~pd.Series(C.columns.isin(["QNBTR", "QNBFK", "KENT", "KLNMA", "ISBTR"]), index=C.columns)
FIYAT = motor.FIYAT[:-1] + (motor.b2(motor.EVREN),)
DF = lambda a: pd.DataFrame(a, index=C.index, columns=C.columns)
c, h, l = CF.to_numpy(), H.fillna(CF).to_numpy(), L.fillna(CF).to_numpy()
pc = np.vstack([c[:1], c[:-1]])
TR = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))


def var_ma(src, n):
    a = 2 / (n + 1)
    f = np.vstack([src[:1] * np.nan, np.diff(src, axis=0)])
    up = pd.DataFrame(np.where(f > 0, f, 0)).rolling(9, min_periods=1).sum().to_numpy()
    dn = pd.DataFrame(np.where(f < 0, -f, 0)).rolling(9, min_periods=1).sum().to_numpy()
    k = np.abs(np.nan_to_num((up - dn) / (up + dn)))
    out = np.full(src.shape, np.nan); v = np.zeros(src.shape[1])
    for t in range(len(src)):
        ok = ~np.isnan(src[t])
        v = np.where(ok, a * k[t] * np.nan_to_num(src[t]) + (1 - a * k[t]) * v, v)
        out[t] = np.where(ok, v, np.nan)
    return out


def iz_stop(ma, fark):
    """MOST / OTT / PMax ortak izleyen stopu: (stop çizgisi, yön)."""
    T, N = ma.shape
    mt = np.full((T, N), np.nan); yon = np.ones((T, N), np.int8)
    ls = np.full(N, np.nan); ss = np.full(N, np.nan); d = np.ones(N, np.int8)
    for t in range(T):
        m, f = ma[t], fark[t]
        ok = ~np.isnan(m) & ~np.isnan(f)
        yl, ys = m - f, m + f
        lp, sp = np.where(np.isnan(ls), yl, ls), np.where(np.isnan(ss), ys, ss)
        yl = np.where(m > lp, np.fmax(yl, lp), yl)
        ys = np.where(m < sp, np.fmin(ys, sp), ys)
        d = np.where(~ok, d, np.where((d == -1) & (m > sp), 1, np.where((d == 1) & (m < lp), -1, d)))
        ls, ss = np.where(ok, yl, ls), np.where(ok, ys, ss)
        mt[t] = np.where(ok, np.where(d == 1, yl, ys), np.nan); yon[t] = d
    return mt, yon


def yukari(a, b):
    r = np.zeros(a.shape, bool); r[1:] = (a[1:] > b[1:]) & (a[:-1] <= b[:-1]); return r


def kaydir(a, n):
    return np.vstack([np.full((n, a.shape[1]), np.nan), a[:-n]])


def ott_cizgi(ma, pct):
    mt, _ = iz_stop(ma, ma * pct / 100)
    return np.where(ma > mt, mt * (200 + pct) / 200, mt * (200 - pct) / 200)


def ikili(a, b):  # al: a, b'yi yukarı keser; sat: aşağı keser; durum: a>b
    return yukari(a, b), yukari(b, a), a > b


def supertrend(n=10, k=3.0):
    atr = pd.DataFrame(TR).ewm(alpha=1 / n, adjust=False, min_periods=n).mean().to_numpy()
    m = (h + l) / 2
    ust = np.full(c.shape[1], np.nan); alt = ust.copy(); d = np.ones(c.shape[1], np.int8)
    yon = np.ones(c.shape, np.int8)
    for t in range(len(c)):
        up, dn = m[t] - k * atr[t], m[t] + k * atr[t]
        u1, d1 = np.where(np.isnan(alt), up, alt), np.where(np.isnan(ust), dn, ust)
        up = np.where(pc[t] > u1, np.fmax(up, u1), up)
        dn = np.where(pc[t] < d1, np.fmin(dn, d1), dn)
        d = np.where((d == -1) & (c[t] > d1), 1, np.where((d == 1) & (c[t] < u1), -1, d))
        alt, ust, yon[t] = up, dn, d
    s = (yon == 1) & ~np.isnan(atr)
    al = np.zeros(c.shape, bool); sat = al.copy()
    al[1:] = s[1:] & (yon[:-1] == -1); sat[1:] = (yon[1:] == -1) & (yon[:-1] == 1)
    return al, sat, s


def alphatrend(k=1.0, n=14):
    atr = pd.DataFrame(TR).rolling(n).mean().to_numpy()
    tp = (h + l + c) / 3
    mf = pd.DataFrame(tp * V.fillna(0).to_numpy()); f = pd.DataFrame(tp).diff()
    p, m = mf.where(f > 0, 0).rolling(n).sum(), mf.where(f < 0, 0).rolling(n).sum()
    mfi = (100 * p / (p + m)).to_numpy()
    at = np.full(c.shape, np.nan); v = np.zeros(c.shape[1])
    for t in range(len(c)):
        up, dn = l[t] - k * atr[t], h[t] + k * atr[t]
        yeni = np.where(mfi[t] >= 50, np.fmax(up, v), np.where(v == 0, dn, np.fmin(dn, v)))
        v = np.where(np.isnan(atr[t]), v, yeni)
        at[t] = np.where(np.isnan(atr[t]), np.nan, v)
    a2 = kaydir(at, 2)
    b, s = yukari(at, a2), yukari(a2, at)
    al = np.zeros(c.shape, bool); sat = al.copy(); durum = al.copy(); d = np.zeros(c.shape[1], np.int8)
    for t in range(len(c)):
        al[t] = b[t] & (d != 1); sat[t] = s[t] & (d != -1)
        d = np.where(al[t], 1, np.where(sat[t], -1, d)); durum[t] = d == 1
    return al, sat, durum


def most(n=3, pct=2.0):
    ma = var_ma(c, n)
    return ikili(ma, iz_stop(ma, ma * pct / 100)[0])


def ott(n=2, pct=1.4):
    ma = var_ma(c, n)
    return ikili(ma, kaydir(ott_cizgi(ma, pct), 2))


def tott(n=40, pct=0.6, band=0.0006):
    ma = var_ma(c, n); o2 = kaydir(ott_cizgi(ma, pct), 2)
    al, sat = yukari(ma, o2 * (1 + band)), yukari(o2 * (1 - band), ma)
    return al, sat, ma > o2 * (1 + band)


def sott(k=500, d=200, pct=0.5):
    lo = pd.DataFrame(l).rolling(k).min().to_numpy(); hi = pd.DataFrame(h).rolling(k).max().to_numpy()
    st = 100 * (c - lo) / np.where(hi > lo, hi - lo, np.nan)
    kk = var_ma(st, d) + 1000
    return ikili(kk, kaydir(ott_cizgi(var_ma(kk, 2), pct), 2))


def hott(n=10, pct=0.6):
    hh = pd.DataFrame(h).rolling(n).max().to_numpy(); ll = pd.DataFrame(l).rolling(n).min().to_numpy()
    ust = kaydir(ott_cizgi(var_ma(hh, 2), pct), 2); alt = kaydir(ott_cizgi(var_ma(ll, 2), pct), 2)
    al, sat = yukari(c, ust), yukari(alt, c)
    return al, sat, c > ust


def pmax(n=10, k=3.0, m=10):
    ma = var_ma((h + l) / 2, m)
    atr = pd.DataFrame(TR).ewm(alpha=1 / n, adjust=False, min_periods=n).mean().to_numpy()
    return ikili(ma, iz_stop(ma, k * atr)[0])


AILE = {
    "SuperTrend": (supertrend, [(10, 3.0), (10, 2.0), (10, 4.0), (20, 3.0), (20, 5.0), (7, 3.0)]),
    "AlphaTrend": (alphatrend, [(1.0, 14), (1.0, 7), (1.0, 28), (2.0, 14), (0.5, 14), (3.0, 14)]),
    "MOST": (most, [(3, 2.0), (3, 5.0), (3, 8.0), (10, 2.0), (10, 5.0), (20, 8.0)]),
    "OTT": (ott, [(2, 1.4), (2, 5.0), (10, 1.4), (10, 3.0), (20, 2.0), (40, 1.0), (2, 10.0)]),
    "TOTT": (tott, [(40, 0.6, 0.0006), (20, 1.0, 0.001), (40, 1.5, 0.002), (10, 2.0, 0.005), (40, 3.0, 0.01)]),
    "SOTT": (sott, [(500, 200, 0.5), (100, 50, 0.5), (250, 100, 0.5), (50, 20, 0.5), (500, 200, 1.0)]),
    "HOTT-LOTT": (hott, [(10, 0.6), (20, 0.6), (10, 2.0), (20, 2.0), (40, 1.0), (50, 3.0)]),
    "PMax": (pmax, [(10, 3.0, 10), (10, 3.0, 3), (10, 2.0, 10), (10, 5.0, 10), (14, 3.0, 20), (20, 4.0, 10)]),
}
gecerli = C.notna().to_numpy() & C.shift(60).notna().to_numpy()
S = {}
for ad, (f, ayarlar) in AILE.items():
    for p in ayarlar:
        al, sat, durum = f(*p)
        S[ad, p] = (b2(DF(al & gecerli)), b2(DF(sat)), b2(DF(durum)))

# piyasa filtresi: XU100 üzerinde aynı indikatörler
def xu_durum(f, p):
    global c, h, l, pc, TR, V
    yedek = c, h, l, pc, TR, V
    x = motor.x
    c, h, l = (x[k].to_numpy(float)[:, None] for k in ("close", "high", "low"))
    pc = np.vstack([c[:1], c[:-1]]); TR = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc))); V = pd.DataFrame(x.volume.to_numpy(float)[:, None])
    r = np.ascontiguousarray(f(*p)[2][:, 0])
    c, h, l, pc, TR, V = yedek
    return r

PIYASA = {"yok": np.ones(len(C), bool), "XU SuperTrend": xu_durum(supertrend, (10, 3.0)), "XU OTT": xu_durum(ott, (20, 2.0)),
          "XU AlphaTrend": xu_durum(alphatrend, (1.0, 14)), "XU MOST": xu_durum(most, (10, 5.0))}
vo = V / V.rolling(20).mean()
oynak = (CF / CF.shift() - 1).rolling(20).std()
r14 = rsi(14)
FIL = {"yok": np.ones(C.shape, bool), "hacim>VA20": b2(vo > 1), "hacim>1.5VA": b2(vo > 1.5), "zirveye_yakin": b2(C > 0.9 * H.rolling(250, min_periods=100).max()),
       "rsi>50": b2(r14 > 50), "rsi<60": b2(r14 < 60), "sakin": b2(oynak.rank(axis=1, pct=True) < 0.4), "dipten_uzak": b2(C > 1.3 * L.rolling(250, min_periods=100).min()),
       "SuperTrend yukarı": S["SuperTrend", (10, 3.0)][2], "AlphaTrend yukarı": S["AlphaTrend", (1.0, 14)][2], "OTT yukarı": S["OTT", (20, 2.0)][2], "PMax yukarı": S["PMax", (10, 3.0, 10)][2]}
SKOR = {"sakin": f2((-oynak).fillna(-9)), "hacim": f2(vo.fillna(0)), "momentum": f2((CF / CF.shift(120)).fillna(0))}
YOK = np.zeros(C.shape, bool)
# çıkış: (kendi sat sinyali mi, hedef ATR, stop ATR, izleyen ATR, en fazla gün)
CIKIS = {"kendi sinyali": (1, 0, 0, 0, 0), "kendi+stop1.5": (1, 0, 1.5, 0, 0), "kendi+hedef4": (1, 4, 0, 0, 0), "kendi+hedef6+stop2": (1, 6, 2, 0, 0),
         "hedef3/30g": (0, 3, 0, 0, 30), "hedef3+stop1.5/20g": (0, 3, 1.5, 0, 20), "hedef6+stop2/40g": (0, 6, 2, 0, 40), "izleyen3": (0, 0, 0, 3, 0), "izleyen5/60g": (0, 0, 0, 5, 60)}
T0, T1 = gun_no("2012-01-01"), gun_no("2024-01-01")
D = [(T0, T1), (T1, gun_no("2026-01-01")), (gun_no("2026-01-01"), len(C))]
BLOK = [gun_no(f"{y}-01-01") for y in range(2012, 2025, 2)]
XUB = np.array([XU.iloc[b - 1] / XU.iloc[a - 1] - 1 for a, b in zip(BLOK, BLOK[1:])])


def kos(g, a, b, acilis=False, skor=None):
    ad, p, f1, f2_, pz, ck, sk = g
    al, sat, _ = S[ad, p]
    kendi, tp, sl, iz, sure = CIKIS[ck]
    return sim(*FIYAT, al & FIL[f1] & FIL[f2_], sat if kendi else YOK, SKOR[sk] if skor is None else skor, PIYASA[pz], 2, tp, sl, iz, sure, acilis, a, b)


def deger(g):
    egri, islem = kos(g, T0, T1)
    cagr, dd = ozet(egri, 0, T1 - T0)
    v = np.array([egri[b - T0 - 1] if b > T0 else 1.0 for b in BLOK])
    uyg = cagr / max(-dd, 0.15) * ((v[1:] / v[:-1] - 1 > XUB).sum() / 6) ** 2
    return uyg * min(1, len(islem) / 150)


def olc(g, **kw):
    out = []
    for a, b in D:
        egri, islem = kos(g, a, b, **kw)
        cg, dd = ozet(egri, 0, b - a)
        out.append((cg * 100, dd * 100, (islem[:, 3] > 0).mean() * 100 if len(islem) else 0))
    return out


fmt = lambda r: " | ".join(f"{x[0]:.0f},{x[1]:.0f},{x[2]:.0f}" for x in r)
if __name__ == "__main__":
    print("A) varsayılan ayar, kendi al/sat sinyali (aynı gün çoksa en sakin) | 2012-23 | 2024-25 | 2026: yıllık,düşüş,kazanma")
    for ad, (f, ay) in AILE.items():
        print(f"{ad:11s}", fmt(olc((ad, ay[0], "yok", "yok", "yok", "kendi sinyali", "sakin"))))
    t = time.time()
    hepsi = [(ad, p, f1, f2_, pz, ck, sk) for (ad, p), (f1, f2_), pz, ck, sk in
             itertools.product(S, itertools.combinations(FIL, 2), PIYASA, CIKIS, SKOR)]
    with ThreadPoolExecutor(2) as havuz:
        puan = []
        for i in range(0, len(hepsi), 20000):
            puan += list(havuz.map(deger, hepsi[i:i + 20000]))
            if time.time() - t > 480:
                break
    print(f"\nB) denenen {len(puan)} / {len(hepsi)}")
    sira = np.argsort(puan)[::-1]
    en = {}
    for i in sira:
        en.setdefault(hepsi[i][0], hepsi[i])
    for ad, g in en.items():
        r = olc(g)
        rast = [np.median([olc(g, skor=f2(DF(np.random.default_rng(k).random(C.shape))))[j][0] for k in range(10)]) for j in (1, 2)]
        print(f"{ad:11s}", fmt(r), f"| ertesi açılış 2026 {olc(g, acilis=True)[2][0]:.0f} | rastgele {rast[0]:.0f},{rast[1]:.0f} ::", g[1:])
