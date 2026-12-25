"""RSI30+hacim girişini iyileştirme: özelliklerin, aynı gündeki tüm hisselere göre fazla getiriyi ayırma gücü.
Seçim yalnız 2012-2023; 2024-2025 ve 2026 sadece kontrol."""
import itertools
from ayar import *

EV = C.notna() & ~pd.Series(C.columns.isin(["QNBTR", "QNBFK", "KENT", "KLNMA", "ISBTR"]), index=C.columns)
U = (EV & ~TAVAN & C.shift(60).notna()).to_numpy(bool)
ut, uj = np.nonzero(U)
G = np.full(c.shape, np.nan)
G[ut, uj] = tekil(ut, uj, c, o, h, a, bb, tb, r70, cf, 2.0, False, 3.0, 0.0, False)[0]
F20 = (CF.shift(-20) / C - 1).to_numpy(float)
import warnings; warnings.filterwarnings("ignore")
gunort = np.nanmean(np.where(U, G, np.nan), axis=1)
f20ort = np.nanmean(np.where(U, F20, np.nan), axis=1)

_, js, ts = liste(30, 1.0, EV & C.shift(60).notna())
alt = R14 < 30
grup = (~alt).cumsum()
sure = alt.astype(int).apply(lambda s: s.groupby(grup[s.name]).cumsum())
dipr = R14.where(alt).apply(lambda s: s.groupby(grup[s.name]).cummin().where(alt[s.name]))
x = pd.Series(XU.to_numpy(), index=TARIH)


def gun(s):
    return np.repeat(s.to_numpy(float)[:, None], C.shape[1], 1)


sig = (kes(R14, 30) & (V > VA) & EV).to_numpy(bool)
OZ = {
    "rsi30_altinda_gun": sure.shift().to_numpy(float),
    "dipteki_en_dusuk_rsi": dipr.shift().to_numpy(float),
    "hacim_kati": (V / VA).to_numpy(float),
    "sma50_uzaklik": (C / sma(50) - 1).to_numpy(float),
    "sma200_uzaklik": (C / sma(200) - 1).to_numpy(float),
    "zirveden_dusus_250g": (C / H.rolling(250, min_periods=60).max() - 1).to_numpy(float),
    "dusus_20g": (C / C.shift(20) - 1).to_numpy(float),
    "endekse_gore_120g": (C / C.shift(120) - 1).to_numpy(float) - gun(x / x.shift(120) - 1),
    "sinyal_gunu_getiri": R.to_numpy(float),
    "mumda_kapanis_yeri": ((C - L) / (H - L).replace(0, np.nan)).to_numpy(float),
    "dipten_tepki_atr": ((C - L.rolling(10).min()) / ATR).to_numpy(float),
    "oynaklik_atr": (ATR / C).to_numpy(float),
    "tl_hacim_sirasi": TL.rank(axis=1, pct=True).to_numpy(float),
    "piyasa_degeri_sirasi": PD_.rank(axis=1, pct=True).to_numpy(float),
    "xu100_sma50_uzaklik": gun(x / x.rolling(50).mean() - 1),
    "xu100_sma200_uzaklik": gun(x / x.rolling(200).mean() - 1),
    "xu100_20g": gun(x / x.shift(20) - 1),
    "ayni_gun_sinyal_sayisi": np.repeat(sig.sum(1).astype(float)[:, None], C.shape[1], 1),
}
df = pd.DataFrame({k: v[ts, js] for k, v in OZ.items()})
df["t"], df["j"] = ts, js
df["g"], df["faz"] = G[ts, js], G[ts, js] - gunort[ts]
df["f20"] = F20[ts, js] - f20ort[ts]
df["agir"] = (df.g <= -0.15).astype(float)
df["yil"] = TARIH[ts].year
df = df[(df.yil >= 2012) & df.g.notna()]
TR, K1, K2 = df[df.yil <= 2023], df[df.yil.between(2024, 2025)], df[df.yil == 2026]


def olcu(d):
    yf = d.groupby("yil").faz.mean()
    return dict(n=len(d), faz=d.faz.mean() * 100, f20=d.f20.mean() * 100, g=d.g.mean() * 100,
                agir=d.agir.mean() * 100, arti_yil=int((yf > 0).sum()), yil=len(yf))


def yaz(ad, q):
    out = f"{ad:62s}"
    for d in (TR, K1, K2):
        m = olcu(d[q(d)])
        out += f" | n={m['n']} faz={m['faz']:+.2f} f20={m['f20']:+.2f} g={m['g']:+.1f} agir={m['agir']:.0f}" + (f" yil+{m['arti_yil']}/{m['yil']}" if m["yil"] > 3 else "")
    print(out)


# koşullar: eşikler yalnız eğitim döneminin dilimlerinden
KOSUL = {}
for k in OZ:
    for p in (.2, .35, .5, .65, .8):
        e = TR[k].quantile(p)
        KOSUL[f"{k}<={e:.3g}"] = (k, -1, e)
        KOSUL[f"{k}>{e:.3g}"] = (k, 1, e)


def maske(d, ad):
    k, y, e = KOSUL[ad]
    return d[k] <= e if y < 0 else d[k] > e


def puanla(q):
    d = TR[q]
    if len(d) < 600:
        return None
    m = olcu(d)
    y1, y2 = d[d.yil <= 2017].faz.mean() * 100, d[d.yil > 2017].faz.mean() * 100
    return dict(m, y1=y1, y2=y2, puan=min(y1, y2))


if __name__ == "__main__":
    yaz("TÜM SİNYALLER", lambda d: d.g.notna())
    tek, cift = [], []
    for ad in KOSUL:
        r = puanla(maske(TR, ad))
        if r:
            tek.append((ad, r))
    for a1, a2 in itertools.combinations(KOSUL, 2):
        if KOSUL[a1][0] == KOSUL[a2][0]:
            continue
        r = puanla(maske(TR, a1) & maske(TR, a2))
        if r:
            cift.append(((a1, a2), r))
    print("denenen tek", len(tek), "ikili", len(cift))
    print("\n-- en iyi tekler (2012-17 ve 2018-23'ün kötüsüne göre)")
    for ad, r in sorted(tek, key=lambda z: -z[1]["puan"])[:8]:
        yaz(ad, lambda d: maske(d, ad))
    print("\n-- en iyi ikililer (fazla getiri sağlam + ağır kayıp ortalamadan az)")
    taban = TR.agir.mean() * 100
    iyi = sorted((z for z in cift if z[1]["agir"] < taban and z[1]["arti_yil"] >= 9), key=lambda z: -z[1]["puan"])
    secilen, gorulen = [], {}
    for ad, r in iyi:
        anahtar = [KOSUL[y][0] for y in ad]
        if any(gorulen.get(k, 0) >= 2 for k in anahtar):
            continue
        for k in anahtar:
            gorulen[k] = gorulen.get(k, 0) + 1
        secilen.append(ad)
        yaz(" & ".join(ad), lambda d: maske(d, ad[0]) & maske(d, ad[1]))
        if len(secilen) == 8:
            break
    # ilk 50 ikilinin kontrol dönemlerinde tutma oranı
    for adi, d in (("2024-25", K1), ("2026", K2)):
        v = [d[maske(d, p[0]) & maske(d, p[1])].faz.mean() * 100 for p, _ in iyi[:50]]
        print(adi, "ilk 50 ikili: ortanca faz", round(float(np.nanmedian(v)), 2), "pozitif", sum(z > 0 for z in v), "/ 50 | tüm sinyal faz", round(d.faz.mean() * 100, 2))
