"""rsi_opt.py çıktısından: kural etkileri, ileri yürüyen seçim, sabit adaylar."""
import pickle

import numpy as np
import pandas as pd

z = np.load("/tmp/rsi_opt.npz")
kombi = pickle.load(open("/tmp/rsi_kombi.pkl", "rb"))
Y, D, B = z["Y"].astype(float), z["D"].astype(float), z["B"]
YIL = np.arange(2012, 2027)
lg = np.log1p(np.maximum(Y, -0.99))
XU = dict(zip(range(2016, 2027), [8.9, 47.6, -20.9, 25.4, 29.1, 25.8, 196.6, 35.6, 31.6, 14.6, -1]))


def skorla(egitim):
    g = lg[:, egitim].mean(axis=1)
    return g / np.maximum(-D[:, egitim].min(axis=1), 0.15)


def secilen(egitim):
    s = skorla(egitim)
    s[B[:, 0] < 8 * egitim.sum()] = -1e9  # yılda en az ~8 işlem
    return np.argsort(-s)


def tanim(i):
    g, pz, hd, st, sr = kombi[i]
    return f"RSI{g[0]} | hacim: {g[1]} | trend: {g[2]} | haber: {g[3]} | endeks: {pz} | hedef: {hd} | stop: {st} | süre: {sr}"


def donem(i, a, b):
    m = (YIL >= a) & (YIL <= b)
    return np.expm1(lg[i, m].sum() / (m.sum() if b < 2026 else m.sum() - 0.02)), D[i, m].min()


print("== Kuralların tek başına etkisi (tüm kombinasyonların medyanı, yıllık getiri%) ==")
g_ = lambda m: np.expm1(np.median(lg[:, m].mean(axis=1)[sec])) * 100
for k, baslik in enumerate(["sev", "hacim", "trend", "haber", "piyasa", "hedef", "stop", "süre"]):
    deger = [(x[0][k] if k < 4 else x[k - 3]) for x in kombi]
    deger = np.array(deger)
    print(f"-- {baslik}: (2012-23 | 2024-26)")
    for v in dict.fromkeys(deger.tolist()):
        sec = deger == (v if deger.dtype.kind != "U" else str(v))
        print(f"   {str(v):32s} {g_(YIL <= 2023):6.0f} | {g_(YIL >= 2024):5.0f}")

print("\n== İleri yürüyen seçim: her yıl yalnız önceki yıllara bakılarak ==")
zincir, zincir50 = [], []
for y in range(2016, 2027):
    s = secilen(YIL < y)
    k = y - 2012
    zincir.append(Y[s[0], k]); zincir50.append(np.median(Y[s[:50], k]))
    print(f"{y}: seçilen {100 * Y[s[0], k]:6.0f}% | ilk 50'nin medyanı {100 * np.median(Y[s[:50], k]):6.0f}% | tüm komb. medyanı {100 * np.median(Y[:, k]):5.0f}% | XU100 {XU[y]:5.0f}%")
for n, v in (("seçilen", zincir), ("ilk 50 medyan", zincir50), ("XU100", [XU[y] / 100 for y in range(2016, 2027)])):
    e = np.cumprod(1 + np.array(v))
    print(f"2016-2026 {n}: yıllık ~%{100 * (e[-1] ** (1 / 11) - 1):.0f}")

for et, m in (("2012-23 ile seçilen", YIL <= 2023), ("tüm veriyle seçilen", YIL <= 2026)):
    s = secilen(m)
    i = s[0]
    print(f"\n== {et} ==\n{tanim(i)}")
    for a, b in ((2012, 2023), (2024, 2026)):
        c_, d_ = donem(i, a, b)
        print(f"  {a}-{b}: yıllık %{100 * c_:.0f}, düşüş %{100 * d_:.0f}")
    print("  yıllar:", {int(y): int(round(100 * v)) for y, v in zip(YIL, Y[i])})
    print(f"  işlem {B[i, 0]:.0f}, kazanan %{100 * B[i, 1] / B[i, 0]:.0f}, en kötü %{100 * B[i, 2]:.0f}, ortalama yatırımda {B[i, 3]:.2f}")
    pickle.dump(kombi[i], open(f"/tmp/rsi_{'a' if m.sum() == 12 else 'b'}.pkl", "wb"))

temel = ((30, "yeşil+hacim", "yok", "yok"), "yok", "min(2ATR,BB üst)", "yok", "yok")
i = kombi.index(temel)
print("\n== Temel (M2'siz, senin çıkışın) ==", [f"{100 * donem(i, a, b)[0]:.0f}/{100 * donem(i, a, b)[1]:.0f}" for a, b in ((2012, 2023), (2024, 2026))], "en kötü", round(float(B[i, 2]) * 100))

# Sabit adayların dönem boyu düşüşü ve boştaki nakde faiz
from rsi_opt import *
YIL = np.array(YIL)

FIY = tuple(np.ascontiguousarray(a) for a in (c, cf, o, h, L_, atr, taban, tavan, ust, orta))


def egri_(k):
    (sev, hac, tr, hb), pz, hd, st, sr = k
    E = (kes(rs, sev) & EVREN & HACIM[hac] & TREND[tr] & HABER[hb]).to_numpy(bool)
    return sim(*FIY, *liste(E), PIYASA[pz], *HEDEF[hd], *STOP[st], SURE[sr])


s = secilen(YIL <= 2023)
rsi30 = next(i for i in s if kombi[i][0][0] == 30)
print("\n== 2012-23 ile seçilen en iyi RSI30 ==\n" + tanim(rsi30))
print("  yıllar:", {int(y): int(round(100 * v)) for y, v in zip(YIL, Y[rsi30])})
print(f"  işlem {B[rsi30, 0]:.0f}, kazanan %{100 * B[rsi30, 1] / B[rsi30, 0]:.0f}, en kötü %{100 * B[rsi30, 2]:.0f}")
for et, k in (("RSI25 aday", kombi[s[0]]), ("RSI30 aday", kombi[rsi30])):
    e = egri_(k)[0]
    for a, b, faiz in ((2012, 2024, 0.12), (2024, 2027, 0.40)):
        i0, i1 = SINIR[a - 2012] - BAS, (SINIR[b - 2012] if b < 2027 else len(C)) - BAS
        v = np.r_[1.0 if i0 == 0 else e[i0 - 1], e[i0:i1]]
        ret = v[1:] / v[:-1] - 1
        # nakit payı yaklaşık: getirinin değişmediği günler tam nakit, diğerleri yarım
        _, n_, _, _, dolu = egri_(k)
        nf = np.cumprod(1 + ret + (1 - dolu) * ((1 + faiz) ** (1 / 250) - 1))
        yil = len(ret) / 250
        dd = (v / np.maximum.accumulate(v) - 1).min()
        dd2 = (nf / np.maximum.accumulate(np.maximum(nf, 1)) - 1).min()
        print(f"  {et} {a}-{b - 1}: faizsiz yıllık %{100 * ((v[-1] / v[0]) ** (1 / yil) - 1):.0f} düşüş %{100 * dd:.0f} | boş nakit %{faiz * 100:.0f} faizle ~%{100 * (nf[-1] ** (1 / yil) - 1):.0f} (tek başına faiz %{faiz * 100:.0f})")
