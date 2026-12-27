"""KAP havuzu fiyat bilgisinin üstüne bir şey ekliyor mu? Yıl yıl ileri doğru model + özellik taraması."""
import re
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, ExtraTreesRegressor
from sklearn.linear_model import Ridge
import derin as D

rng = np.random.default_rng(0)


def hazirla(ad):
    d = pd.read_pickle(f"/tmp/ozellik_{ad}.pkl")
    d = d[~d.acik].reset_index(drop=True)
    ay = d.tarih.dt.strftime("%Y-%m")
    for h in ("fazla", "fazla20", "fazla60"):
        x = d[h].clip(d[h].quantile(.01), d[h].quantile(.99))
        d["g_" + h] = x - x.groupby(ay).transform("mean")
    d["ay"] = ay
    return d


def adlandir(c):
    m = re.match(r"k_b(\d+)_(\d+)", c)
    if m:
        return f"{D.BASLIK[int(m[1])][:60]} ({m[2]}g)"
    m = re.match(r"k_w(\d+)_(\d+)", c)
    if m:
        return f"kelime '{D.KEL[int(m[1])]}' ({m[2]}g)"
    return c


for ad in ("T2", "RSI30"):
    d = hazirla(ad)
    kume = {"fiyat": [c for c in d if c.startswith("f_")], "kap": [c for c in d if c.startswith("k_")],
            "kar": [c for c in d if c.startswith("q_")]}
    kume["fiyat+kap"] = kume["fiyat"] + kume["kap"]
    kume["fiyat+kar"] = kume["fiyat"] + kume["kar"]
    kume["hepsi"] = kume["fiyat"] + kume["kap"] + kume["kar"]
    print(f"\n===== {ad}: {len(d)} kapanmış işlem. Test 2022-26, her yıl yalnız önceki yıllarla eğitilir")
    print("Sütun: en kötü %20'ye denilen işlemlerin / kalanların ay içi fazla getirisi (puan), sıra korelasyonu, yıl yıl (kalan-en kötü)")
    for h in ("fazla", "fazla20"):
        for ks, kol in kume.items():
            if not kol:
                continue
            X = d.reindex(columns=kol).astype(float)
            if ks != "fiyat" and ks != "fiyat+kar":
                X[[c for c in kol if c.startswith("k_")]] = X[[c for c in kol if c.startswith("k_")]].fillna(0)
            for mad, yap in (("gbm", lambda: HistGradientBoostingRegressor(max_depth=3, learning_rate=.02, max_iter=200, min_samples_leaf=150, l2_regularization=5)),
                             ("orman", lambda: ExtraTreesRegressor(300, min_samples_leaf=40, max_features=.3, n_jobs=-1, random_state=0))):
                tahmin = pd.Series(np.nan, d.index)
                kotu = pd.Series(False, d.index)
                for yil in range(2022, 2027):
                    egit = d.tarih < pd.Timestamp(f"{yil}-01-01") - pd.Timedelta(days=90)
                    test = d.tarih.dt.year == yil
                    M = yap().fit(X[egit].fillna(-999), d["g_" + h][egit])
                    tahmin[test] = M.predict(X[test].fillna(-999))
                    kotu[test] = tahmin[test] < np.quantile(M.predict(X[egit].fillna(-999)), .2)
                t = d[tahmin.notna()]
                k, g = kotu[t.index], t["g_" + h]
                yillar = [(g[(t.tarih.dt.year == y) & ~k].mean() - g[(t.tarih.dt.year == y) & k].mean()) * 100 for y in range(2022, 2027)]
                print(f"{h:8s}{ks:10s}{mad:6s} kötü {g[k].mean() * 100:+.2f} ({k.sum()}) kalan {g[~k].mean() * 100:+.2f} | ρ {tahmin[t.index].corr(g, method='spearman'):+.3f} | " +
                      " ".join(f"{v:+.1f}" for v in yillar))
    # özellik taraması: 2020-23'te seç, 2024-26'da sına
    e, y = (d.tarih.dt.year <= 2023).to_numpy(), (d.tarih.dt.year >= 2024).to_numpy()
    g = d.g_fazla.to_numpy()
    maskeler = {}
    for c in [c for c in d if c.startswith(("k_", "q_", "f_"))]:
        x = d[c].to_numpy(float)
        if c.startswith("k_") and c not in ("k_yogunluk", "k_tepki10"):
            m = np.nan_to_num(x) > 0
            maskeler[c] = m
        else:
            if np.isfinite(x).sum() < 500:
                continue
            alt, ust = np.nanquantile(x[e], [.2, .8])
            maskeler[c + f" <= {alt:.3g}"] = x <= alt
            maskeler[c + f" >= {ust:.3g}"] = x >= ust

    def tara(g):
        out = []
        for c, m in maskeler.items():
            a, b_ = m & e, m & y
            if a.sum() < 50 or b_.sum() < 50:
                continue
            f1 = g[a].mean() - g[~m & e].mean()
            tstat = f1 / (g[e].std() / np.sqrt(a.sum()))
            out.append((c, f1, tstat, g[b_].mean() - g[~m & y].mean(), a.sum(), b_.sum()))
        return out

    out = tara(g)
    sec = [o for o in out if abs(o[2]) >= 2.3]
    tuttu = [o for o in sec if o[1] * o[3] > 0 and abs(o[3]) >= .007]
    # şans ölçüsü: getiriler ay içinde karıştırılınca kaç tanesi "tutuyor"
    ay = d.ay.to_numpy()
    sans = []
    for _ in range(30):
        gk = g.copy()
        for i in pd.Series(ay).groupby(ay).indices.values():
            gk[i] = rng.permutation(gk[i])
        o2 = [o for o in tara(gk) if abs(o[2]) >= 2.3]
        sans.append((len(o2), sum(1 for o in o2 if o[1] * o[3] > 0 and abs(o[3]) >= .007)))
    print(f"tarama: {len(out)} özellik denendi; 2020-23'te seçilen {len(sec)} (şansla beklenen {np.mean([s[0] for s in sans]):.0f}); 2024-26'da tutan {len(tuttu)} (şansla {np.mean([s[1] for s in sans]):.0f})")
    for c, f1, ts, f2, n1, n2 in sorted(tuttu, key=lambda o: -abs(o[1] + o[3]))[:30]:
        bas, *gerisi = c.split(" ", 1)
        print(f"  {adlandir(bas)} {gerisi[0] if gerisi else ''}: {f1 * 100:+.1f} ({n1}) -> {f2 * 100:+.1f} ({n2})")
