"""RSI30+hacim: kasa sayısı, kademeli alım, RSI ve hacim ortalaması uzunlukları. 5 hisse hariç, öncelik piyasa değeri."""
import sys
from yeni import *

DONEM["2012-19"] = (gun_no("2012-01-01"), gun_no("2020-01-01"))
D = ("2012-19", "2020-23", "2024-25", "2026")


@njit(cache=False)
def port(K, bas, aday, c, o, h, a, cf, tb, tp, sk, parca, adim, t0, t1):
    """K ayrı kasa. Her kasa parasının 1/parca'sı ile girer; ilk alışın her 'adim' altındaki kapanışta bir parça daha ekler."""
    nakit = np.full(K, 1.0 / K); adet = np.zeros(K); hisse = np.full(K, -1)
    ilk = np.zeros(K); mal = np.zeros(K); atr0 = np.zeros(K); alinan = np.zeros(K, np.int64); butce = np.zeros(K)
    egri = np.zeros(t1 - t0); n = 0; kazan = 0
    for t in range(t0, t1):
        cikan = np.full(K, -1)
        for k in range(K):
            j = hisse[k]
            if j < 0 or np.isnan(c[t, j]):
                continue
            ort = mal[k] / adet[k]
            p = -1.0
            if h[t, j] >= ort + tp * atr0[k]:
                p = max(o[t, j], ort + tp * atr0[k])
            elif sk > 0 and c[t, j] <= ilk[k] - sk * atr0[k] and not tb[t, j]:
                p = c[t, j]
            elif alinan[k] < parca and c[t, j] <= ilk[k] * (1 - adim * alinan[k]):
                tutar = min(butce[k], nakit[k])
                adet[k] += tutar / c[t, j]; mal[k] += tutar; nakit[k] -= tutar; alinan[k] += 1
            if p > 0:
                nakit[k] += adet[k] * p
                n += 1
                if p > ort:
                    kazan += 1
                adet[k] = 0.0; hisse[k] = -1; cikan[k] = j
        for i in range(bas[t], bas[t + 1]):
            bos = -1
            for k in range(K):
                if hisse[k] < 0:
                    bos = k
                    break
            if bos < 0:
                break
            j = aday[i]
            var = False
            for k in range(K):
                if hisse[k] == j or cikan[k] == j:
                    var = True
            if var:
                continue
            butce[bos] = nakit[bos] / parca
            hisse[bos] = j; adet[bos] = butce[bos] / c[t, j]; mal[bos] = butce[bos]; nakit[bos] -= butce[bos]
            ilk[bos] = c[t, j]; atr0[bos] = a[t, j]; alinan[bos] = 1
        v = 0.0
        for k in range(K):
            v += nakit[k]
            if hisse[k] >= 0:
                v += adet[k] * cf[t, hisse[k]]
        egri[t - t0] = v
    return egri, n, kazan


def hazirla(m):
    m = b2(m & EV) & ~tv
    return liste(m, "piyasa_degeri"), [liste(m, "rastgele", k) for k in range(30)]


def satir(ad, L, K=2, sk=3.0, parca=1, adim=0.0, tp=2.0):
    out = f"{ad:34s}"
    for d in D:
        def olc3(l):
            e, n, kz = port(K, *l, c, o, h, a, cf, tb, tp, sk, parca, adim, *DONEM[d])
            return ((e[-1] ** (250 / len(e)) - 1) * 100, (e / np.maximum.accumulate(np.maximum(e, 1)) - 1).min() * 100)
        v = olc3(L[0]); r = np.median([olc3(l) for l in L[1]], axis=0)
        out += f"| {v[0]:.0f},{v[1]:.0f} r{r[0]:.0f},{r[1]:.0f} "
    print(out)


base = hazirla(kes(R14, 30) & (V > VA))
for sk, ad in ((3.0, "3ATR stop"), (0.0, "stopsuz")):
    print(f"\n== kasa sayısı, {ad}")
    for K in (1, 2, 3, 4, 5, 6, 8, 10):
        satir(f"{K} kasa", base, K=K, sk=sk)
    print(f"== kademeli alım, {ad}")
    for adi, parca, adim in (("tek seferde", 1, 0.0), ("yarı + %10 düşünce yarı", 2, .10), ("yarı + %20 düşünce yarı", 2, .20), ("üçte bir, -%10, -%20", 3, .10)):
        for K in (2, 4):
            satir(f"{adi} ({K} kasa)", base, K=K, sk=sk, parca=parca, adim=adim)
print("\n== RSI uzunluğu / seviye / hacim ortalaması (2 kasa, 3ATR)")
sonuc = []
for n in (7, 9, 14, 21):
    r = rsi(n)
    for sev in (25, 30, 35):
        for vn in (10, 20, 30, 50):
            L = hazirla(kes(r, sev) & (V > V.rolling(vn).mean()))
            satir(f"RSI{n} seviye{sev} VA{vn}", L)
