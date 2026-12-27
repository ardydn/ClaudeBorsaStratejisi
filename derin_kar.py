"""Çeyreklik kâr: tüm bilanço açıklamaları ve T2/RSI30 sinyalleri."""
import numpy as np, pandas as pd
import derin as D, basabas as b
from motor import TARIH

xu, cf = D.xu, b.cf
rows = []
for j, s in enumerate(b.SEMBOL):
    g = D.G.get(s)
    if g is None or s not in D.CEYREK:
        continue
    gorulen = set()
    for z in g.zaman[g.title == "Finansal Rapor"].to_numpy():
        don = D.donem_of(z)
        if don in gorulen:
            continue
        gorulen.add(don)
        u = D.tarih64.searchsorted((z - np.timedelta64(18, "h")).astype("datetime64[D]") + D.gun)  # tepkinin ilk günü
        if u < 1 or u + 61 >= b.T or np.isnan(cf[u - 1, j]) or TARIH[u] < pd.Timestamp("2020-01-01"):
            continue
        r = D.kar_ozellik(s, z)
        r["donem"] = f"{don[0]}-{don[1]:02d}"
        r["yil"] = TARIH[u].year
        r["tepki"] = cf[u + 1, j] / cf[u - 1, j] - xu[u + 1] / xu[u - 1]
        for n in (20, 60):
            r[f"sonra{n}"] = cf[u + 1 + n, j] / cf[u + 1, j] - xu[u + 1 + n] / xu[u + 1]
        rows.append(r)
e = pd.DataFrame(rows)
for h in ("sonra20", "sonra60"):
    x = e[h].clip(e[h].quantile(.01), e[h].quantile(.99))
    e[h] = x - x.groupby(e.donem).transform("mean")
e["yari"] = np.where(e.yil <= 2023, "2020-23", "2024-26")
print(f"\nBİLANÇO AÇIKLAMASI: {len(e)} olay. Açıklamadan 2 gün sonra alınırsa, aynı dönem ortalamasına göre fazla getiri (puan)")
for ad in ("kar_degisim", "faal_degisim", "satis_degisim", "tepki"):
    v = e.dropna(subset=[ad]).copy()
    v["dilim"] = v.groupby("donem")[ad].transform(lambda s: np.ceil(s.rank(pct=True) * 5))
    print(ad, "dilim 1 (en kötü) -> 5 (en iyi)")
    print((v.groupby(["yari", "dilim"])[["sonra20", "sonra60"]].mean() * 100).unstack().round(1).to_string())
for ad in ("zararda", "kara_gecti", "zarara_dustu"):
    print(ad, (e.groupby(["yari", e[ad]])[["sonra20", "sonra60"]].mean() * 100).round(1).to_dict("index"))

for ad in ("T2", "RSI30"):
    d = pd.read_pickle(f"/tmp/ozellik_{ad}.pkl")
    d = d[~d.acik]
    d["ay"] = d.tarih.dt.strftime("%Y-%m")
    x = d.fazla.clip(d.fazla.quantile(.01), d.fazla.quantile(.99))
    d["g"] = x - x.groupby(d.ay).transform("mean")
    print(f"\n{ad}: koşul | 2020-23 n, ay içi fark (puan), endekse fazla | 2024-26 aynı")
    for etiket, m in (("son bilanço: çeyrek zararda", d.q_zararda == 1), ("kâr yıllık düştü (< -0.33)", d.q_kar_degisim < -.33),
                      ("kâr yıllık güçlü arttı (> 0.33)", d.q_kar_degisim > .33), ("zarara düştü", d.q_zarara_dustu == 1), ("kâra geçti", d.q_kara_gecti == 1),
                      ("faaliyet kârı düştü (< -0.33)", d.q_faal_degisim < -.33), ("bilançoya tepki < -%5", d.q_tepki < -.05), ("bilançoya tepki > +%5", d.q_tepki > .05),
                      ("bilanço son 10 günde", d.q_gun <= 10), ("bilanço 15g içinde bekleniyor", d.q_bilanco_yakin == 1),
                      ("son 10g haber tepkisi < -%5", d.k_tepki10 < -.05), ("son 10g haber tepkisi > +%10", d.k_tepki10 > .10),
                      ("son 30g içeriden satış bildirimi", d.k_icSat30 > 0), ("son 30g içeriden alım bildirimi", d.k_icAl30 > 0),
                      ("bildirim yoğunluğu 2 katı", d.k_yogunluk >= 2)):
        s = f"{etiket:36s}"
        for a, c in ((2020, 2023), (2024, 2026)):
            yy = d.tarih.dt.year.between(a, c)
            v, o = d[yy & m.fillna(False)], d[yy & ~m.fillna(False)]
            s += f"| {len(v):5d} {(v.g.mean() - o.g.mean()) * 100:+.1f} {v.fazla.mean() * 100:+.1f} "
        print(s)
