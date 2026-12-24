"""B'nin tüm sinyallerini tek tek işletir; zararın hangi koşullarda yoğunlaştığını arar."""
from varyant import *

sig = temel & kesisim & pd.DataFrame(np.repeat(xu_ok[:, None], C.shape[1], 1), index=C.index, columns=C.columns)
s50, s200 = sma(50), sma(200)
genislik = ((C > s50) & EVREN).sum(axis=1) / EVREN.sum(axis=1)
xs = lambda s: pd.DataFrame(np.repeat(s.to_numpy()[:, None], C.shape[1], 1), index=C.index, columns=C.columns)
OZ = {
    "XU100 SMA50'ye uzaklık": xs(XU / XU.rolling(50).mean() - 1),
    "XU100 20 günlük getiri": xs(XU / XU.shift(20) - 1),
    "piyasa genişliği (SMA50 üstü oran)": xs(genislik),
    "aynı gün sinyal sayısı": xs(sig.sum(axis=1).astype(float)),
    "hissenin SMA20'ye uzaklığı": C / s20 - 1,
    "hissenin SMA200'e uzaklığı": C / s200 - 1,
    "oynaklık (ATR/fiyat)": ATR / CF,
    "RSI14": rsi(14),
    "hacim / 20g ortalama": V / V.rolling(20).mean().shift(),
    "alış günü yükselişi": R,
    "60 günlük getiri": CF / CF.shift(60) - 1,
    "250g zirveye uzaklık": C / H.rolling(250, min_periods=100).max() - 1,
}
OZ = {k: f(v) for k, v in OZ.items()}
g = sig.to_numpy(bool)
kayit = []
for j in range(C.shape[1]):
    for t in np.flatnonzero(g[:, j]):
        if t < T0 or tavan[t, j]:
            continue
        alis, a0, tepe, bekle = c[t, j], atr[t, j], c[t, j], False
        for u in range(t + 1, len(C)):
            if np.isnan(c[u, j]):
                continue
            fiyat = None
            if h[u, j] >= alis + 6 * a0:
                fiyat = max(o[u, j], alis + 6 * a0); neden = "kar al"
            else:
                tepe = max(tepe, c[u, j])
                a1 = c[u, j] < s10n[u, j]; a2 = c[u, j] <= alis - 1.5 * a0; a3 = c[u, j] <= tepe - 3 * atr[u, j]
                if (a1 or a2 or a3) and not bekle:
                    bekle = True; neden = "zarar kes" if a2 else "iz süren" if a3 else "SMA10"
                if bekle and not taban[u, j]:
                    fiyat = c[u, j]
            if fiyat is not None:
                kayit.append((t, j, fiyat / alis - 1, u - t, neden, *[OZ[k][t, j] for k in OZ]))
                break
df = pd.DataFrame(kayit, columns=["t", "j", "r", "gun", "neden", *OZ])
df["donem"] = np.where(df.t < T1, "2012-23", "2024-26")
for ad, x in df.groupby("donem"):
    print(f"\n{ad}: {len(x)} sinyal, kazanan %{100 * (x.r > 0).mean():.0f}, ort %{100 * x.r.mean():.2f}, kazanan ort %{100 * x.r[x.r > 0].mean():.1f}, kaybeden ort %{100 * x.r[x.r <= 0].mean():.1f}")
    print(x.groupby("neden").agg(adet=("r", "size"), ort=("r", "mean"), gun=("gun", "median")).round(3).to_string())
    l = x[x.r <= 0]
    print("kaybedenlerin %", round(100 * (l.gun <= 3).mean()), "'i ilk 3 günde kapanıyor")
print("\nözellik: düşük / orta / yüksek üçte bir -> ortalama % (kazanan %)   [sınırlar 2012-23'ten]")
egitim = df[df.donem == "2012-23"]
for k in OZ:
    q = egitim[k].quantile([1 / 3, 2 / 3]).to_numpy()
    grup = np.searchsorted(q, df[k].to_numpy())
    s = f"{k:36s} sınır {q[0]:.3f}/{q[1]:.3f}"
    for d_ in ("2012-23", "2024-26"):
        s += f" | {d_}:"
        for i in range(3):
            r = df.r[(grup == i) & (df.donem == d_)]
            s += f" {100 * r.mean():5.2f}({100 * (r > 0).mean():2.0f})"
    print(s)
