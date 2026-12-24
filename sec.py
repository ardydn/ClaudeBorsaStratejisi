"""Aday seçimi (yalnız 2012-2023), sonra kilitli 2024-2026 ve dayanıklılık testleri."""
import json

from ara import *

g_ = pickle.load(open("/tmp/evrim1.pkl", "rb"))


def komsular(g):
    for i in range(len(GEN)):
        if i == 0:
            continue
        for v in range(len(GEN[i])):
            if v != g[i]:
                yield g[:i] + (v,) + g[i + 1:]


def aile(g):
    return GEN[0][g[0]].rstrip("0123456789_.<")


adaylar, sayac = [], {}
for g in sorted(g_, key=lambda g: -g_[g][0]):
    anahtar = (g[0], g[5], g[10])
    if anahtar in sayac or sum(1 for a in adaylar if a[0] == g[0]) >= 8:
        continue
    sayac[anahtar] = 1
    adaylar.append(g)
    if len(adaylar) == 250:
        break
# her düşüş sınırı için de aday bulunsun
for lo, hi in ((0.2, 0.3), (0.3, 0.4)):
    ek = [g for g in g_ if lo < -g_[g][2] <= hi and g_[g][5] >= 150 and g_[g][3] >= 5]
    adaylar += sorted(ek, key=lambda g: -g_[g][1])[:60]
saglam = {}
with ThreadPoolExecutor(2) as havuz:
    for g in adaylar:
        s = list(havuz.map(degerlendir, list(komsular(g))))
        saglam[g] = (np.median([a[0] for a in s]), np.median([a[1] for a in s]), np.median([a[2] for a in s]))
secim = {}
for ad, lo, hi in (("A (düşüş<=%20)", 0, 0.2), ("B (düşüş<=%30)", 0.2, 0.3), ("C (düşüş<=%40)", 0.3, 0.4)):
    uygun = [g for g in adaylar if lo < -g_[g][2] <= hi and g_[g][3] >= 5 and g not in secim.values()
             and all(aile(g) != aile(h) for h in secim.values())]
    # komşu medyanı en yüksek olan
    secim[ad] = max(uygun, key=lambda g: saglam[g][1] / max(-saglam[g][2], 0.15))
pickle.dump(secim, open("/tmp/secim.pkl", "wb"))

S24, S25, S26, SON = gun_no("2024-01-01"), gun_no("2025-01-01"), gun_no("2026-01-01"), len(C)


def yillar(g, **kw):
    egri, islem = kos(g, t0=S24, t1=SON, **kw)
    cagr, dd = ozet(egri, 0, SON - S24)
    d_ = [1.0, egri[S25 - S24 - 1], egri[S26 - S24 - 1], egri[-1]]
    return cagr, dd, [d_[i + 1] / d_[i] - 1 for i in range(3)], islem


yz = lambda v: f"{v * 100:.0f}%"
print("XU100 2024/25/26:", [yz(XU.iloc[b - 1] / XU.iloc[a - 1] - 1) for a, b in ((S24, S25), (S25, S26), (S26, SON))])
for ad, g in secim.items():
    print("\n=====", ad, [GEN[i][v] for i, v in enumerate(g)])
    u = g_[g]
    print("2012-23: yillik", yz(u[1]), "dd", yz(u[2]), "blok", u[3], "islem", u[5], "| komsu medyani yillik", yz(saglam[g][1]), "dd", yz(saglam[g][2]))
    egri, _ = kos(g, t1=T1)
    d_ = [1.0] + [egri[gun_no(f"{y + 1}-01-01") - T0 - 1] for y in range(2012, 2024)]
    print("yillar 2012-23", [yz(d_[i + 1] / d_[i] - 1) for i in range(12)])
    cagr, dd, y, islem = yillar(g)
    r = islem[:, 3]
    print("KILITLI 2024-26: yillik", yz(cagr), "dd", yz(dd), "yillar", [yz(v) for v in y])
    print(f"  islem {len(r)} kazanan {yz((r > 0).mean())} ort {r.mean() * 100:.2f}% medyan {np.median(r) * 100:.2f}% en kotu {yz(r.min())} en iyi {yz(r.max())} tutma {np.mean(islem[:, 2] - islem[:, 1]):.1f} gun")
    for etiket, kw in (("ertesi acilis", dict(acilis=True)), ("3 pozisyon", dict(K=3)), ("4 pozisyon", dict(K=4))):
        c2, d2, y2, _ = yillar(g, **kw)
        e2, _ = kos(g, t1=T1, **kw)
        c1, d1 = ozet(e2, 0, T1 - T0)
        print(f"  {etiket}: 2012-23 {yz(c1)}/{yz(d1)} | 2024-26 {yz(c2)}/{yz(d2)}")
    for kayma in (0.002, 0.005):
        f = np.prod(1 - kayma / 2 * np.ones(len(r)))
        print(f"  islem basi kayma {kayma:.1%}: 2024-26 yillik ~{yz((1 + cagr) * f ** (250 / (SON - S24)) - 1)}")
    en_iyi = np.sort(r)[-10:]
    print("  en iyi 10 islem olmasa 2024-26 toplam kat:", round(egri_son if (egri_son := np.prod(1 + r / 2) / np.prod(1 + en_iyi / 2)) else 0, 2), "(hepsiyle", round(np.prod(1 + r / 2), 2), ")")
    rng = np.random.default_rng(0)
    puanlar = SKOR[GEN[10][g[10]]]
    sonuc = []
    for _ in range(100):
        SKOR[GEN[10][g[10]]] = np.ascontiguousarray(rng.random(C.shape))
        sonuc.append(yillar(g)[0])
    SKOR[GEN[10][g[10]]] = puanlar
    print("  aday hisseler rastgele secilse 2024-26 yillik: %10/50/90 =", [yz(v) for v in np.percentile(sonuc, [10, 50, 90])])
