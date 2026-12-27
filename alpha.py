"""Kullanıcının 'AlphaTrend BIST' Pine kodunun birebir testi (alış/satış sonraki açılışta)."""
import numpy as np, pandas as pd
import motor
from motor import C, CF, O, H, L, V, ATR, XU, SEMBOL, TARIH

ele = ["QNBTR", "QNBFK", "KENT", "KLNMA", "ISBTR"]
c, o, h, l, v, a14 = (x.to_numpy(float) for x in (C, O, H, L, V, ATR))
T = len(TARIH)
xr = motor.d[motor.d.sembol == "XU100"].set_index("tarih").sort_index().reindex(TARIH)


def supertrend_yon(o_, h_, l_, c_):
    pc = c_.shift()
    tr = pd.concat([h_ - l_, (h_ - pc).abs(), (l_ - pc).abs()], axis=1).max(axis=1)
    a = tr.ewm(alpha=.1, adjust=False, min_periods=10).mean().to_numpy()
    hl2, cl = ((h_ + l_) / 2).to_numpy(), c_.to_numpy()
    up, dn, t, out = np.nan, np.nan, 1, []
    for i in range(len(cl)):
        u, d_ = hl2[i] - 3 * a[i], hl2[i] + 3 * a[i]
        u1, d1 = (up if not np.isnan(up) else u), (dn if not np.isnan(dn) else d_)
        if i and cl[i - 1] > u1:
            u = max(u, u1)
        if i and cl[i - 1] < d1:
            d_ = min(d_, d1)
        up, dn = u, d_
        t = 1 if t == -1 and cl[i] > d1 else -1 if t == 1 and cl[i] < u1 else t
        out.append(t)
    return np.array(out)


xu_yon = supertrend_yon(xr.open, xr.high, xr.low, xr.close)


def durum(j, carpan, n=14):
    """Hissenin kendi barlarında AlphaTrend yukarı durumu."""
    i = np.flatnonzero(~np.isnan(c[:, j]) & (v[:, j] > 0))
    if len(i) < 60:
        return i, None
    H_, L_, C_, V_ = (pd.Series(x[i, j]) for x in (h, l, c, v))
    pc = C_.shift()
    tr = pd.concat([H_ - L_, (H_ - pc).abs(), (L_ - pc).abs()], axis=1).max(axis=1)
    atr = tr.rolling(n).mean().to_numpy()
    tp = (H_ + L_ + C_) / 3
    f = tp.diff()
    poz_ = (tp * V_).where(f > 0, 0).rolling(n).sum()
    neg = (tp * V_).where(f < 0, 0).rolling(n).sum()
    mfi = (100 - 100 / (1 + poz_ / neg)).to_numpy()
    at = np.full(len(i), np.nan)
    yuk, out = False, np.zeros(len(i), bool)
    for t in range(len(i)):
        u, d_ = L_[t] - atr[t] * carpan, H_[t] + atr[t] * carpan
        once = 0 if t == 0 or np.isnan(at[t - 1]) else at[t - 1]
        at[t] = (once if u < once else u) if mfi[t] >= 50 else (once if d_ > once else d_)
        if t >= 3:
            if at[t] > at[t - 2] and at[t - 1] <= at[t - 3]:
                yuk = True
            if at[t] < at[t - 2] and at[t - 1] >= at[t - 3]:
                yuk = False
        out[t] = yuk
    return i, out


def islemler(carpan=.5, filtre=True, iz=3.0, kilitli=False, cache={}):
    rows = []
    for j, s in enumerate(SEMBOL):
        if s in ele:
            continue
        if (j, carpan) not in cache:
            cache[j, carpan] = durum(j, carpan)
        i, yuk = cache[j, carpan]
        if yuk is None:
            continue
        tut = yuk & (xu_yon[i] == 1) if filtre else yuk
        poz, hazir, zirve, stop, giris = False, True, np.nan, -np.inf, None
        for k, t in enumerate(i[:-1]):
            if TARIH[t] < pd.Timestamp("2015-01-01"):
                continue
            if not tut[k]:
                hazir = True
            if poz:
                zirve = max(o[t, j] if np.isnan(zirve) else zirve, c[t, j])
            if not poz and tut[k] and hazir:
                poz, hazir, zirve, stop = True, False, np.nan, -np.inf
                giris = i[k + 1], t
            elif poz:
                sev = zirve - iz * a14[t, j]
                stop = max(stop, sev) if kilitli else sev
                if not tut[k] or c[t, j] < stop:
                    poz = False
                    cik = i[k + 1]
                    rows.append((s, j, giris[1], giris[0], cik, o[cik, j] / o[giris[0], j] - 1,
                                 XU.iloc[cik] / XU.iloc[giris[0]] - 1))
    return pd.DataFrame(rows, columns=["s", "j", "sinyal", "giris", "cikis", "ret", "xu"]).dropna()


DON = [("2015-19", 2015, 2019), ("2020-23", 2020, 2023), ("2024-26", 2024, 2026)]
mom = (C / C.shift(120) - 1).fillna(-9).to_numpy()


def portfoy(d, a, z):
    """İki eşit kasa; aynı günde en güçlü 120 günlük momentum önce. Yıllık %, en büyük düşüş %."""
    d = d[TARIH[d.sinyal].year.to_series(index=d.index).between(a, z)]
    gunler = np.flatnonzero((TARIH.year >= a) & (TARIH.year <= z))
    gir = {t: g.assign(p=mom[g.sinyal, g.j]).sort_values("p", ascending=False) for t, g in d.groupby("giris")}
    nakit, poz, egri = [.5, .5], [None, None], []
    cf = CF.to_numpy()
    for t in gunler:
        for q in range(2):
            if poz[q] and poz[q][1] == t:
                nakit[q] = poz[q][2] * o[t, poz[q][0]]; poz[q] = None
        for r in gir.get(t, pd.DataFrame()).itertuples():
            if None not in poz:
                break
            if any(p and p[0] == r.j for p in poz):
                continue
            q = poz.index(None)
            poz[q] = (r.j, r.cikis, nakit[q] / o[t, r.j]); nakit[q] = 0
        egri.append(sum(nakit) + sum(p[2] * cf[t, p[0]] for p in poz if p))
    e = np.array(egri)
    return (e[-1] ** (250 / len(e)) - 1) * 100, (e / np.maximum.accumulate(np.maximum(e, 1)) - 1).min() * 100


def satir(ad, d):
    s = f"{ad:34s}"
    for n, a, z in DON:
        e = d[TARIH[d.sinyal].year.to_series(index=d.index).between(a, z)]
        p = portfoy(d, a, z)
        s += f"| {n}: {len(e)} işlem ort {e.ret.mean()*100:.1f} med {e.ret.median()*100:.1f} kaz {(e.ret>0).mean()*100:.0f} fazla {(e.ret-e.xu).mean()*100:.1f} ağır {(e.ret<=-.15).mean()*100:.1f} ; kasa {p[0]:.0f},{p[1]:.0f} "
    print(s, flush=True)


for ad, kw in (("KOD (0.5, filtre, iz 3)", {}), ("çarpan 1", {"carpan": 1.0}), ("XU100 filtresiz", {"filtre": False}),
               ("iz 2", {"iz": 2.0}), ("iz 4", {"iz": 4.0}), ("iz yok", {"iz": 99.0}), ("iz 3, stop yalnız yukarı", {"kilitli": True})):
    satir(ad, islemler(**kw))
for n, a, z in DON:
    x = XU[(TARIH.year >= a) & (TARIH.year <= z)]
    print(n, "XU100 yıllık", round(((x.iloc[-1] / x.iloc[0]) ** (250 / len(x)) - 1) * 100))
