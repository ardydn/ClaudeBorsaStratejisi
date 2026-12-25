"""T2 girişi sabit; tüm çıkış seçenekleri (stopsuz, ATR/yüzde stop, ATR/Bollinger hedef, süre)."""
import itertools
from yeni import *

DONEM["2012-19"] = (gun_no("2012-01-01"), gun_no("2020-01-01"))
D = ("2012-19", "2020-23", "2024-25", "2026")
BB = np.ascontiguousarray((s20 + 2 * std).shift().to_numpy(float))


@njit(cache=False)
def port(bas, aday, c, o, h, a, cf, tb, bb, tp, bbm, sk, sp, sr, t0, t1):
    nakit = np.array([.5, .5]); adet = np.zeros(2); hisse = np.array([-1, -1])
    alis = np.zeros(2); atr0 = np.zeros(2); gun = np.array([0, 0])
    egri = np.zeros(t1 - t0); g = np.zeros(4000); n = 0
    for t in range(t0, t1):
        c0 = -1; c1 = -1
        for k in range(2):
            j = hisse[k]
            if j < 0 or np.isnan(c[t, j]):
                continue
            hed = alis[k] + tp * atr0[k] if tp > 0 else np.inf
            if bbm and bb[t, j] > alis[k]:
                hed = min(hed, bb[t, j])
            p = -1.0
            if h[t, j] >= hed:
                p = max(o[t, j], hed)
            elif not tb[t, j]:
                v = c[t, j]
                if (sk > 0 and v <= alis[k] - sk * atr0[k]) or (sp > 0 and v <= alis[k] * (1 - sp)) or (sr > 0 and t - gun[k] >= sr):
                    p = v
            if p > 0:
                nakit[k] = adet[k] * p
                g[n] = p / alis[k] - 1; n += 1
                hisse[k] = -1
                if k == 0: c0 = j
                else: c1 = j
        for i in range(bas[t], bas[t + 1]):
            if hisse[0] >= 0 and hisse[1] >= 0:
                break
            j = aday[i]
            if j == c0 or j == c1 or j == hisse[0] or j == hisse[1]:
                continue
            k = 0 if hisse[0] < 0 else 1
            hisse[k] = j; alis[k] = c[t, j]; atr0[k] = a[t, j]; gun[k] = t
            adet[k] = nakit[k] / c[t, j]; nakit[k] = 0.0
        v = nakit[0] + nakit[1]
        for k in range(2):
            if hisse[k] >= 0:
                v += adet[k] * cf[t, hisse[k]]
        egri[t - t0] = v
    return egri, g[:n]


m = maske("sma5x20_hacim", "endeks>sma50")
L = liste(m, "momentum")
RL = [liste(m, "rastgele", k) for k in range(20)]


def olc2(lst, p, d):
    e, g = port(*lst, c, o, h, a, cf, tb, BB, *p, *DONEM[d])
    return ((e[-1] ** (250 / len(e)) - 1) * 100, (e / np.maximum.accumulate(np.maximum(e, 1)) - 1).min() * 100,
            (g > 0).mean() * 100)


def satir(p):
    return np.array([olc2(L, p, d) for d in D]), np.array([np.median([olc2(l, p, d)[:2] for l in RL], axis=0) for d in D])


STOP = [(0, 0), (1, 0), (1.5, 0), (2, 0), (3, 0), (0, .05), (0, .08), (0, .10)]
HEPSI = [(tp, bbm, sk, sp, sr) for tp, bbm, (sk, sp), sr in itertools.product((2, 3, 4, 6, 0), (False, True), STOP, (0, 10, 20, 30))
         if tp or bbm or sr]
SEC = {"T2 (3ATR, stop1.5ATR, 20g)": (3, False, 1.5, 0, 20), "stopsuz, 20g": (3, False, 0, 0, 20), "al-tut: stopsuz, süresiz": (3, False, 0, 0, 0),
       "stop yok, 2ATR": (2, False, 0, 0, 0), "stop %5": (3, False, 0, .05, 20), "stop %10": (3, False, 0, .10, 20), "stop 3ATR": (3, False, 3, 0, 20),
       "hedef 2ATR": (2, False, 1.5, 0, 20), "hedef 4ATR": (4, False, 1.5, 0, 20), "hedef 6ATR": (6, False, 1.5, 0, 20),
       "Bollinger veya 3ATR (yakın olan)": (3, True, 1.5, 0, 20), "yalnız Bollinger": (0, True, 1.5, 0, 20), "süresiz": (3, False, 1.5, 0, 0)}
for ad, p in SEC.items():
    v, r = satir(p)
    print(f"{ad:34s}", " | ".join(f"{int(x[0])},{int(x[1])} k{int(x[2])} r{int(y[0])},{int(y[1])}" for x, y in zip(v, r)))
tum = {p: satir(p) for p in HEPSI}
b = tum[(3, False, 1.5, 0, 20)]
iyi = [p for p, (v, r) in tum.items() if (v[:, 0] >= b[0][:, 0]).all() and (v[:, 1] >= b[0][:, 1]).all()]
print("denenen", len(tum), "| dört dönemde hem getiri hem düşüşte T2'yi geçen:", len(iyi), iyi[:6])
# rastgele sıraya göre (seçim şansından arındırılmış) en iyiler: dört dönemin en kötü getiri/düşüş oranı
puan = sorted(tum, key=lambda p: -min(tum[p][1][:, 0] / -tum[p][1][:, 1]))[:5]
for p in puan:
    v, r = tum[p]
    print("sağlam", p, " | ".join(f"{int(x[0])},{int(x[1])} r{int(y[0])},{int(y[1])}" for x, y in zip(v, r)))
