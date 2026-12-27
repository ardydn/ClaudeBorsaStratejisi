"""Sinyalden SONRA gelen duyurular, önceden bilinebilen takvim ve tüm başlıkların taraması."""
import numpy as np, pandas as pd
import basabas as b, kap_test as k
from motor import TARIH

ham = pd.read_csv("data/kap.csv.gz", usecols=["publishDate", "stockCode", "relatedStocks", "title", "summary"])
ham["zaman"] = pd.to_datetime(ham.publishDate, format="%d.%m.%Y %H:%M:%S", errors="coerce")
ham["hisse"] = (ham.stockCode.fillna("") + "," + ham.relatedStocks.fillna("")).str.findall(r"[A-Z0-9]{4,6}")
ham = ham.explode("hisse").dropna(subset=["hisse", "zaman", "title"])
KAP = {h: g.sort_values("zaman") for h, g in ham.groupby("hisse")}
BASLIK = ham.title.value_counts()
TUR = {"finansal rapor": r"^Finansal Rapor", "temettü": r"Kar Payı|Kâr Payı", "genel kurul": r"Genel Kurul",
       "yeni iş": r"Yeni İş|İhale Süreci|Sözleşme İmzalan", "geri alım": r"Geri Alınmasına", "sermaye artırımı": r"Sermaye Artırımı - Azaltımı"}
xu = b.XU.to_numpy()


def islemler(ad):
    S = b.SIG[ad] & b.evren & ~b.tv & ~np.isnan(b.a)
    rows = []
    for j in np.flatnonzero(S.any(0)):
        g = KAP.get(b.SEMBOL[j])
        if g is None:
            continue
        z, bas = g.zaman, g.title
        m = {t: z[bas.str.contains(p, regex=True)].to_numpy() for t, p in TUR.items()}
        son = -1
        for t in np.flatnonzero(S[:, j]):
            if t <= son or TARIH[t] < pd.Timestamp("2020-01-01"):
                continue
            son, px = b.cikis(t, j, b.AYAR[ad], 0, "-")
            simdi = (TARIH[t] + pd.Timedelta(hours=17, minutes=50)).to_datetime64()
            gun = np.timedelta64(1, "D")
            var = lambda tt, a, c: bool(((m[tt] > simdi + a * gun) & (m[tt] <= simdi + c * gun)).any())
            r = {"yil": TARIH[t].year, "ay": TARIH[t].strftime("%Y-%m"), "fazla": px / b.c[t, j] - 1 - (xu[min(son, b.T - 1)] / xu[t] - 1)}
            for tt in TUR:
                for n in (2, 7):
                    r[f"SONRA {n}g {tt}"] = var(tt, 0, n)
            # o gün bilinebilenler
            for n in (7, 15):
                r[f"BİLİNEN {n}g içinde bilanço beklenir (geçen yılın tarihi)"] = var("finansal rapor", -365, -365 + n)
            r["BİLİNEN son 60g temettü bildirimi"] = var("temettü", -60, 0)
            r["BİLİNEN son 21g genel kurul bildirimi"] = var("genel kurul", -21, 0)
            onceki = set(bas[(z.to_numpy() <= simdi) & (z.to_numpy() > simdi - 10 * gun)])
            r["basliklar"] = onceki
            rows.append(r)
    d = pd.DataFrame(rows)
    d["f"] = d.fazla.clip(d.fazla.quantile(.01), d.fazla.quantile(.99))
    d["g"] = d.f - d.groupby("ay").f.transform("mean")
    return d


def fark(d, maske):
    return (d.g[maske].mean() - d.g[~maske].mean()) * 100


rng = np.random.default_rng(0)
for ad in ("T2", "RSI30"):
    d = islemler(ad)
    aylar = d.ay.astype("category").cat.codes.to_numpy()
    n_ay = aylar.max() + 1
    print(f"\n=== {ad}: {len(d)} işlem. varsa-yoksa farkı, puan [%90] | 2020-23 / 2024-26 | n")
    for c in [x for x in d.columns if x.startswith(("SONRA", "BİLİNEN"))]:
        v = d[c].to_numpy()
        s = np.zeros((n_ay, 4))
        np.add.at(s, aylar, np.c_[d.g * v, v, d.g * ~v, ~v])
        i = rng.integers(0, n_ay, (2000, n_ay))
        t = s[i].sum(1)
        boot = (t[:, 0] / t[:, 1] - t[:, 2] / t[:, 3]) * 100
        e, y = d.yil <= 2023, d.yil >= 2024
        print(f"{c:55s} {fark(d, v):+.1f} [{np.nanpercentile(boot, 5):+.1f},{np.nanpercentile(boot, 95):+.1f}] | {fark(d[e], d[c][e]):+.1f} / {fark(d[y], d[c][y]):+.1f} | {v.sum()}")
    print("-- tüm başlıklar (önceki 10g): 2020-23'te |fark|>=1 olanlar, 2024-26 sonucu")
    denenen = 0
    for bas in BASLIK.index:
        v = d.basliklar.map(lambda s: bas in s)
        e, y = d.yil <= 2023, d.yil >= 2024
        if v[e].sum() < 40 or v[y].sum() < 40:
            continue
        denenen += 1
        a, c = fark(d[e], v[e]), fark(d[y], v[y])
        if abs(a) >= 1:
            print(f"{bas[:70]:72s} {a:+.1f} ({v[e].sum()}) -> {c:+.1f} ({v[y].sum()}) {'TUTTU' if a * c > 0 and abs(c) >= .7 else 'tutmadı'}")
    print("denenen başlık:", denenen)
