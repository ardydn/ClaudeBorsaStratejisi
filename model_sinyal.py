"""Tüm veriyle (fiyat+hacim+KAP+kâr) her gün hisse sıralayan model; yıl yıl ileri doğru test."""
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, ExtraTreesRegressor
from sklearn.linear_model import Ridge
import derin as D, kap_test as k, basabas as b, karsilastir as K
from motor import C, H, L, V, XU, TARIH, SEMBOL, EVREN, rsi, sma

T, N = C.shape
c, cf, tb, tv = b.c, b.cf, b.tb, b.tv
x = XU.to_numpy()
evren = K.evren
df = lambda a: pd.DataFrame(a, index=TARIH, columns=SEMBOL)

# ---- fiyat/hacim
F = {}
for n in (1, 5, 10, 20, 60, 120, 250):
    F[f"r{n}"] = (C / C.shift(n) - 1).to_numpy()
for n in (20, 50, 200):
    F[f"sma{n}"] = (C / C.rolling(n).mean() - 1).to_numpy()
F["rsi"] = rsi(14).to_numpy()
F["tepe"] = (C / H.rolling(250, min_periods=60).max()).to_numpy()
F["hacim"] = (V / V.rolling(20).mean()).to_numpy()
F["hacim5"] = (V.rolling(5).mean() / V.rolling(60).mean()).to_numpy()
F["atr"] = b.a / c
F["oynaklik"] = (C.pct_change(fill_method=None).rolling(60).std()).to_numpy()
F["tl"] = (C * V).rolling(60, min_periods=20).median().rank(axis=1, pct=True).to_numpy()
F["kapanis_yeri"] = ((C - L) / (H - L).replace(0, np.nan)).to_numpy()
XU_ = pd.Series(x, index=TARIH)
for ad, s in (("xu20", XU_.pct_change(20)), ("xu60", XU_.pct_change(60)), ("xu50", XU_ / XU_.rolling(50).mean() - 1), ("xu200", XU_ / XU_.rolling(200).mean() - 1)):
    F[ad] = np.repeat(s.to_numpy()[:, None], N, 1)
F["alpha2"] = K.al_sinyali(K.alpha_yuk(.5) & K.xu50ust[:, None]).astype(float)
F["alpha_yukari"] = K.alpha_yuk(.5).astype(float)

# ---- KAP: bildirim, yayımlandığı günün 17:50'sinden sonraysa ertesi işlem gününe yazılır
ham = D.ham
gun = (ham.zaman + pd.Timedelta(hours=6, minutes=10)).dt.normalize()
ti = TARIH.searchsorted(gun.to_numpy())
ji = ham.hisse.map({s: j for j, s in enumerate(SEMBOL)}).to_numpy()
metin = k.kucuk(ham.title) + " " + k.kucuk(ham.summary)
KAT = dict(k.KAT)
KAT["tedbir"] = r"brüt takas|tedbir|tek fiyat|yakın izleme"
for ad, desen in KAT.items():
    m = np.zeros((T, N))
    sec = metin.str.contains(desen, regex=True).to_numpy() & (ti < T)
    np.add.at(m, (ti[sec], ji[sec]), 1)
    for n in (5, 30):
        F[f"kap_{ad}_{n}"] = df(m).rolling(n, min_periods=1).sum().to_numpy()

# ---- çeyreklik kâr (açıklandığı günden itibaren)
Q = {a: np.full((T, N), np.nan) for a in ("kar_degisim", "faal_degisim", "satis_degisim", "zararda", "kara_gecti", "zarara_dustu", "tepki", "yas")}
for j, s in enumerate(SEMBOL):
    g = D.G.get(s)
    if g is None or s not in D.CEYREK:
        continue
    olay, gorulen = [], set()
    for z in g.zaman[g.title == "Finansal Rapor"]:
        don = D.donem_of(z)
        if don not in gorulen:
            gorulen.add(don)
            u = TARIH.searchsorted((z + pd.Timedelta(hours=6, minutes=10)).normalize())
            if 0 < u < T:
                olay.append((u, z))
    for u, z in olay:
        for a, v in D.kar_ozellik(s, z).items():
            Q[a][u:u + 130, j] = v
        Q["yas"][u:u + 130, j] = np.arange(min(130, T - u))
        Q["tepki"][u:u + 130, j] = cf[u, j] / cf[u - 1, j] - x[u] / x[u - 1]
F.update({"q_" + a: v for a, v in Q.items()})

adlar = list(F)
X = np.stack([np.asarray(F[a], np.float32) for a in adlar], axis=2)
ileri = {}
for n in (10, 20, 60):
    y = np.full((T, N), np.nan)
    y[:-n] = cf[n:] / cf[:-n] - (x[n:] / x[:-n])[:, None]
    y = np.clip(y, -.4, .6)
    ileri[n] = y - np.nanmean(np.where(evren, y, np.nan), axis=1, keepdims=True)  # aynı günün hisselerine göre

bas, t2022 = b.gun_no("2020-01-01"), b.gun_no("2022-01-01")
KAPli = np.array([a.startswith(("kap_", "q_")) for a in adlar])


def tahmin(n, model, kolon):
    P = np.full((T, N), np.nan)
    for yil in range(2022, 2027):
        t0 = b.gun_no(f"{yil}-01-01")
        t1 = b.gun_no(f"{yil + 1}-01-01") if yil < 2026 else T
        ti_, ji_ = np.nonzero(evren[bas:t0 - n - 1] & ~np.isnan(ileri[n][bas:t0 - n - 1]))
        ti_ += bas
        sec = slice(None, None, 3)  # komşu günler neredeyse aynı: üçte biri yeter
        A, hedef = X[ti_[sec], ji_[sec]][:, kolon], ileri[n][ti_[sec], ji_[sec]]
        tt, jj = np.nonzero(evren[t0:t1])
        tt += t0
        B = X[tt, jj][:, kolon]
        if model == "gbm":
            M = HistGradientBoostingRegressor(max_depth=3, learning_rate=.02, max_iter=250, min_samples_leaf=500, l2_regularization=10, random_state=0).fit(A, hedef)
        elif model == "orman":
            A, B = np.nan_to_num(A, nan=-99), np.nan_to_num(B, nan=-99)
            M = ExtraTreesRegressor(150, min_samples_leaf=200, max_features=.3, n_jobs=-1, random_state=0).fit(A, hedef)
        else:
            sirala = lambda Z: np.nan_to_num(pd.DataFrame(Z).rank(pct=True).to_numpy() - .5)
            M = Ridge(alpha=100).fit(sirala(A), hedef)
            B = sirala(B)
        P[tt, jj] = M.predict(B)
    return P


def portfoy(P, tut, kasa, endeks_sart, t0=t2022, t1=T, rast=None):
    """Boş kasaya o gün en yüksek puanlı hisse (yalnız ilk 5 puan içinden); tut gün sonra satılır."""
    nakit, poz, egri, isl = [1 / kasa] * kasa, [None] * kasa, [], []
    for t in range(t0, t1):
        sat = set()
        for q in range(kasa):
            p = poz[q]
            if p and t - p[1] >= tut and not np.isnan(c[t, p[0]]) and not tb[t, p[0]]:
                nakit[q] = p[2] * c[t, p[0]]; isl.append(c[t, p[0]] / c[p[1], p[0]] - 1); sat.add(p[0]); poz[q] = None
        if None in poz and (not endeks_sart or K.xu50ust[t]):
            ad = np.flatnonzero(evren[t] & ~tv[t] & ~np.isnan(P[t]))
            ad = ad[np.argsort(-P[t, ad])]
            ad = ad[:max(5, kasa)]
            if rast is not None:
                ad = rast.permutation(np.flatnonzero(evren[t] & ~tv[t]))
            for j in ad:
                if None not in poz:
                    break
                if j in sat or any(p and p[0] == j for p in poz):
                    continue
                q = poz.index(None)
                poz[q] = (j, t, nakit[q] / c[t, j]); nakit[q] = 0
        egri.append(sum(nakit) + sum(p[2] * cf[t, p[0]] for p in poz if p))
    e = np.array(egri)
    isl = np.array(isl)
    return e[-1] * 100, (e / np.maximum.accumulate(np.maximum(e, 1)) - 1).min() * 100, isl


def yil_yil(P, tut, kasa, sart):
    out = []
    for yil in range(2022, 2027):
        t1 = b.gun_no(f"{yil + 1}-01-01") if yil < 2026 else T
        out.append(portfoy(P, tut, kasa, sart, b.gun_no(f"{yil}-01-01"), t1)[0])
    return out


print("2022-2026, 100 bin ->  (XU100:", round(x[-1] / x[t2022 - 1] * 100), "bin; yıl yıl XU100:",
      [round(x[(b.gun_no(f'{y + 1}-01-01') if y < 2026 else T) - 1] / x[b.gun_no(f'{y}-01-01') - 1] * 100) for y in range(2022, 2027)], ")")
rg = np.random.default_rng(0)
for tut in (10, 20, 60):
    for kasa in (2, 5):
        r = np.array([portfoy(np.zeros((T, N)), tut, kasa, False, rast=rg)[0] for _ in range(60)])
        print(f"RASTGELE seçim tut={tut} kasa={kasa}: ortanca {np.median(r):.0f}bin (%90 {np.percentile(r, 90):.0f})")
for n in (10, 20, 60):
    for kume, kolon in (("hepsi", np.ones(len(adlar), bool)), ("yalnız fiyat", ~KAPli)):
        for model in ("gbm", "orman", "dogrusal"):
            P = tahmin(n, model, kolon)
            g = ileri[n][t2022:]
            m = evren[t2022:] & ~np.isnan(g) & ~np.isnan(P[t2022:])
            ic = pd.DataFrame(np.where(m, P[t2022:], np.nan)).rank(axis=1).corrwith(pd.DataFrame(np.where(m, g, np.nan)).rank(axis=1), axis=1).mean()
            for sart in (False, True):
                s = f"ufuk {n:2d} {kume:12s} {model:8s} {'XU>SMA50' if sart else '        '} ic {ic:+.3f}"
                for kasa in (2, 5):
                    p, dd, isl = portfoy(P, n, kasa, sart)
                    s += f" | {kasa} kasa {p:.0f}bin düşüş {dd:.0f}% kazanan {(isl > 0).mean() * 10:.1f}/10"
                if sart:
                    s += " | yıl yıl (5 kasa) " + " ".join(f"{v:.0f}" for v in yil_yil(P, n, 5, sart))
                print(s, flush=True)
# karşılaştırma: AlphaTrend-2 aynı dönem
r = K.olc(*K.alpha(.5, "sma50", 3.0, "hacim+sma50"), 2022, 2026)
print(f"AlphaTrend-2 2022-26: {r['para']:.0f}bin (kötü {r['kotu']:.0f}, iyi {r['iyi']:.0f}) düşüş {r['dusus']:.0f}%")
