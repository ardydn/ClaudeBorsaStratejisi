"""RSI30+hacim: çıkış/stop/hedef/seviye taraması. Garip grafikler elenir. İki ayrı kasa, öncelik piyasa değeri."""
import sys
from motor import *
from numba import njit

f = pd.read_csv("data/dolasim.csv").drop_duplicates("sembol").set_index("sembol").float_shares_percent_current.reindex(C.columns)
mc = pd.read_csv("data/piyasa_degeri.csv").drop_duplicates("sembol").set_index("sembol").piyasa_degeri.reindex(C.columns)
ham = pano("close")
PD_ = ham.ffill() / ham.ffill().iloc[-1] * mc
# Garip grafik: fiilî dolaşım < %7 ya da 60 günlük medyan TL hacmi o günkü hisselerin en alt %20'sinde
LIKIT = TL.rank(axis=1, pct=True) > 0.20
TEMIZ = LIKIT & ~pd.Series(f < 7, index=C.columns) & C.notna()
HEPSI = C.notna() & TL.notna()

R14 = rsi(14)
VA = V.rolling(20).mean()
BB = (C.rolling(20).mean() + 2 * C.rolling(20).std(ddof=0)).shift()
R70 = (R14 < 70) & (R14.shift() >= 70)
c, o, h, l, a, bb = (np.ascontiguousarray(x.to_numpy(float)) for x in (C, O, H, L, ATR, BB))
cf, tb, tv, r70 = CF.to_numpy(float), b2(TABAN), b2(TAVAN), b2(R70)
T = len(C)
PDG = np.nan_to_num(PD_.to_numpy(float))


@njit(cache=False)
def cikis(t, j, c, o, h, a, bb, tb, r70, tpk, bbmod, slk, slp, rcik):
    """Girişten sonraki çıkış: (gün, fiyat); açık kalırsa gün=-1."""
    g = c[t, j]
    for u in range(t + 1, c.shape[0]):
        if np.isnan(c[u, j]):
            continue
        hed = g + tpk * a[t, j] if tpk > 0 else np.inf
        if bbmod and bb[u, j] > g:
            hed = min(hed, bb[u, j])
        if h[u, j] >= hed:
            return u, max(o[u, j], hed)
        if not tb[u, j]:
            if (slk > 0 and c[u, j] <= g - slk * a[t, j]) or (slp > 0 and c[u, j] <= g * (1 - slp)) or (rcik and r70[u, j]):
                return u, c[u, j]
    return -1, 0.0


@njit(cache=False)
def portfoy(bas, adaylar, c, o, h, a, bb, tb, r70, cf, tpk, bbmod, slk, slp, rcik, t0, t1):
    nakit = np.array([0.5, 0.5])
    adet = np.zeros(2)
    hisse = np.array([-1, -1])
    cg = np.array([-1, -1])
    cfy = np.zeros(2)
    egri = np.zeros(t1 - t0)
    n = 0
    kazan = 0
    for t in range(t0, t1):
        cikan0 = -1
        cikan1 = -1
        for k in range(2):
            if hisse[k] >= 0 and cg[k] == t:
                nakit[k] = adet[k] * cfy[k]
                if k == 0:
                    cikan0 = hisse[k]
                else:
                    cikan1 = hisse[k]
                hisse[k] = -1
        for i in range(bas[t], bas[t + 1]):
            if hisse[0] >= 0 and hisse[1] >= 0:
                break
            j = adaylar[i]
            if j == cikan0 or j == cikan1 or j == hisse[0] or j == hisse[1]:
                continue
            k = 0 if hisse[0] < 0 else 1
            u, p = cikis(t, j, c, o, h, a, bb, tb, r70, tpk, bbmod, slk, slp, rcik)
            hisse[k] = j
            adet[k] = nakit[k] / c[t, j]
            nakit[k] = 0.0
            cg[k] = u
            cfy[k] = p
            n += 1
            if u >= 0 and p > c[t, j]:
                kazan += 1
        v = nakit[0] + nakit[1]
        for k in range(2):
            if hisse[k] >= 0:
                v += adet[k] * cf[t, hisse[k]]
        egri[t - t0] = v
    return egri, n, kazan


@njit(cache=False)
def tekil(ts, js, c, o, h, a, bb, tb, r70, cf, tpk, bbmod, slk, slp, rcik):
    """Her sinyali ayrı işlem say: getiri, tutulan gün, açık mı."""
    n = len(ts)
    g = np.zeros(n)
    s = np.zeros(n)
    acik = np.zeros(n, np.bool_)
    for i in range(n):
        t, j = ts[i], js[i]
        u, p = cikis(t, j, c, o, h, a, bb, tb, r70, tpk, bbmod, slk, slp, rcik)
        if u < 0:
            u, p, acik[i] = c.shape[0] - 1, cf[-1, j], True
        g[i] = p / c[t, j] - 1
        s[i] = u - t
    return g, s, acik


def liste(seviye, kat, evren, tohum=None):
    m = (kes(R14, seviye) & (V > VA * kat) & evren).to_numpy(bool) & ~tv
    ts, js = np.nonzero(m)
    anahtar = -PDG[ts, js] if tohum is None else np.random.default_rng(tohum).random(len(ts))
    s = np.lexsort((anahtar, ts))
    ts, js = ts[s], js[s]
    return np.searchsorted(ts, np.arange(T + 1)), js, ts


DONEM = {"2012-23": (gun_no("2012-01-01"), gun_no("2024-01-01")),
         "2024-25": (gun_no("2024-01-01"), gun_no("2026-01-01")),
         "2026": (gun_no("2026-01-01"), T)}


def getiri(egri):
    return (egri[-1] ** (250 / len(egri)) - 1) * 100


def dusus(egri):
    return (egri / np.maximum.accumulate(np.maximum(egri, 1)) - 1).min() * 100


def olc(listeler, p, donem):
    t0, t1 = DONEM[donem]
    out = []
    for bas, js, _ in listeler:
        e, n, k = portfoy(bas, js, c, o, h, a, bb, tb, r70, cf, *p, t0, t1)
        out.append((getiri(e), dusus(e), (e[-1] - 1) * 100, n))
    return np.array(out)


def sinyal_olc(lst, p, donem):
    t0, t1 = DONEM[donem]
    _, js, ts = lst
    m = (ts >= t0) & (ts < t1)
    g, s, acik = tekil(ts[m], js[m], c, o, h, a, bb, tb, r70, cf, *p)
    return dict(n=len(g), ort=g.mean() * 100, med=np.median(g) * 100, kazanan=(g > 0).mean() * 100,
                gun=s.mean(), gunluk=g.sum() / s.sum() * 100, acik=acik.mean() * 100,
                agir=(g <= -0.20).mean() * 100)


HEDEF = [(k, False) for k in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0)] + [(k, True) for k in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0)] + [(0.0, True), (0.0, False)]
STOP = [(0.0, 0.0)] + [(k, 0.0) for k in (1.5, 2.0, 3.0, 4.0, 5.0)] + [(0.0, p) for p in (.05, .08, .10, .12, .15, .20, .30)]
CIKIS = [(tpk, bbm, sk, sp, rc) for tpk, bbm in HEDEF for sk, sp in STOP for rc in (False, True) if tpk > 0 or bbm or rc]
