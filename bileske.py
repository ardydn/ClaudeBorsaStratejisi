"""~25 indikatörden ~70 koşul; puan kombinasyonunu genetik arama YALNIZ 2012-2019'da kurar, 2020-2026'da tek sefer sınanır."""
import numpy as np, pandas as pd
import basabas as b, karsilastir as K
from motor import C, H, L, V, O, XU, TARIH, SEMBOL

T, N = C.shape
c, cf = b.c, b.cf
x = XU.to_numpy()
evren = K.evren


def gostergeler(o, h, l, c, v):
    g = {}
    sma = lambda s, n: s.rolling(n).mean()
    ema = lambda s, n: s.ewm(span=n, adjust=False, min_periods=n).mean()
    rma = lambda s, n: s.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    pc = c.shift()
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    atr = rma(tr, 14)
    d = c.diff()
    rsi = 100 - 100 / (1 + rma(d.clip(lower=0), 14) / rma((-d).clip(lower=0), 14))
    g["RSI>50"], g["RSI>70"], g["RSI<30"], g["RSI 30 yukarı"] = rsi > 50, rsi > 70, rsi < 30, (rsi > 30) & (rsi.shift() <= 30)
    ll, hh = l.rolling(14).min(), h.rolling(14).max()
    k = sma(100 * (c - ll) / (hh - ll), 3)
    g["Stoch K>D"], g["Stoch<20"], g["Stoch>80"] = k > sma(k, 3), k < 20, k > 80
    sr = sma(100 * (rsi - rsi.rolling(14).min()) / (rsi.rolling(14).max() - rsi.rolling(14).min()), 3)
    g["StochRSI K>D"], g["StochRSI<20"], g["StochRSI>80"] = sr > sma(sr, 3), sr < 20, sr > 80
    tp = (h + l + c) / 3
    cci = (tp - sma(tp, 20)) / (0.015 * (tp - sma(tp, 20)).abs().rolling(20).mean())
    g["CCI>100"], g["CCI<-100"], g["CCI>0"] = cci > 100, cci < -100, cci > 0
    f = tp.diff()
    mfi = 100 - 100 / (1 + (tp * v).where(f > 0, 0).rolling(14).sum() / (tp * v).where(f < 0, 0).rolling(14).sum())
    g["MFI>50"], g["MFI>80"], g["MFI<20"] = mfi > 50, mfi > 80, mfi < 20
    macd = ema(c, 12) - ema(c, 26)
    sig = ema(macd, 9)
    g["MACD>sinyal"], g["MACD>0"], g["MACD yukarı kesti"] = macd > sig, macd > 0, (macd > sig) & (macd.shift() <= sig.shift())
    up, dn = h.diff(), -l.diff()
    pdi = 100 * rma(up.where((up > dn) & (up > 0), 0), 14) / atr
    mdi = 100 * rma(dn.where((dn > up) & (dn > 0), 0), 14) / atr
    adx = rma(100 * (pdi - mdi).abs() / (pdi + mdi), 14)
    g["DI+>DI-"], g["ADX>25"], g["ADX<20"], g["ADX yükseliyor"] = pdi > mdi, adx > 25, adx < 20, adx > adx.shift(5)
    au = h.rolling(26).apply(np.argmax, raw=True) * 4
    ad = l.rolling(26).apply(np.argmin, raw=True) * 4
    g["Aroon yukarı>aşağı"], g["Aroon yukarı>70"] = au > ad, au > 70
    mfm = ((c - l) - (h - c)) / (h - l).replace(0, np.nan)
    cmf = (mfm.fillna(0) * v).rolling(20).sum() / v.rolling(20).sum()
    g["CMF>0"], g["CMF>0.1"] = cmf > 0, cmf > .1
    obv = (np.sign(d).fillna(0) * v).cumsum()
    g["OBV>ortalaması"] = obv > ema(obv, 20)
    for n in (10, 20, 60, 120):
        r = c / c.shift(n) - 1
        g[f"{n}g getiri>0"] = r > 0
    g["10g %10+ yükseldi"], g["10g %10+ düştü"] = c / c.shift(10) > 1.1, c / c.shift(10) < .9
    s20, sd = sma(c, 20), c.rolling(20).std()
    g["BB üstü aşıldı"], g["BB altı"], g["BB orta üstü"] = c > s20 + 2 * sd, c < s20 - 2 * sd, c > s20
    g["BB dar"] = (sd / s20) < (sd / s20).rolling(120).quantile(.25)
    for n in (5, 20, 50, 200):
        g[f"fiyat>SMA{n}"] = c > sma(c, n)
    g["SMA5>SMA20"], g["SMA20>SMA50"], g["SMA50>SMA200"] = sma(c, 5) > sma(c, 20), sma(c, 20) > sma(c, 50), sma(c, 50) > sma(c, 200)
    vwma = (c * v).rolling(20).sum() / v.rolling(20).sum()
    g["VWMA>SMA"] = vwma > s20
    g["20g zirve kırıldı"] = c > h.rolling(20).max().shift()
    g["55g zirve kırıldı"] = c > h.rolling(55).max().shift()
    g["yıllık zirveye %10 yakın"] = c > .9 * h.rolling(250, min_periods=100).max()
    g["yıllık zirveden %40+ aşağı"] = c < .6 * h.rolling(250, min_periods=100).max()
    med = (h + l) / 2
    lo, hi = med.rolling(10).min(), med.rolling(10).max()
    z = (2 * ((med - lo) / (hi - lo) - .5)).fillna(0).clip(-.99, .99).ewm(alpha=.33, adjust=False).mean().clip(-.99, .99)
    fis = (0.5 * np.log((1 + z) / (1 - z))).ewm(alpha=.5, adjust=False).mean()
    g["Fisher yükseliyor"], g["Fisher<-1.5"] = fis > fis.shift(), fis < -1.5
    g["hacim>VA20"], g["hacim>2xVA20"] = v > sma(v, 20), v > 2 * sma(v, 20)
    g["hacim artışta"] = sma(v, 5) > sma(v, 60)
    g["yeşil mum"], g["tepeye yakın kapanış"] = c > o, (c - l) > .7 * (h - l)
    g["ATR düşük (<%4)"], g["ATR yüksek (>%6)"] = atr / c < .04, atr / c > .06
    return g


M = None
for j in range(N):
    i = np.flatnonzero(~np.isnan(c[:, j]) & (V.iloc[:, j].to_numpy() > 0))
    if len(i) < 60 or not evren[:, j].any():
        continue
    g = gostergeler(*(pd.Series(a.to_numpy()[i, j]) for a in (O, H, L, C, V)))
    if M is None:
        adlar = list(g)
        M = np.zeros((T, N, len(adlar)), bool)
    for k, a in enumerate(adlar):
        M[i, j, k] = g[a].fillna(False).to_numpy(bool)
# piyasa koşulları
XS = pd.Series(x)
for a, s in (("XU100>SMA50", XS > XS.rolling(50).mean()), ("XU100>SMA200", XS > XS.rolling(200).mean()), ("XU100 20g>0", XS > XS.shift(20))):
    adlar.append(a)
    M = np.concatenate([M, np.broadcast_to(s.to_numpy()[:, None, None], (T, N, 1))], axis=2)
K_ = len(adlar)
print("koşul sayısı", K_)

# --- arama: yalnız 2012-2019. Ölçü: en yüksek puanlı %5'in 20 günlük endeks üstü getirisi, iki yarının KÖTÜSÜ
f20 = np.full((T, N), np.nan)
f20[:-20] = np.clip(cf[20:] / cf[:-20] - (x[20:] / x[:-20])[:, None], -.4, .6)
yarilar = []
for a0, a1 in (("2012-01-01", "2016-01-01"), ("2016-01-01", "2019-12-01")):
    t0, t1 = b.gun_no(a0), b.gun_no(a1)
    tt, jj = np.nonzero(evren[t0:t1] & ~np.isnan(f20[t0:t1]))
    yarilar.append((M[tt + t0, jj].astype(np.float32), f20[tt + t0, jj]))
rg = np.random.default_rng(0)
sayac = 0


def uygunluk(w):
    global sayac
    sayac += 1
    out = []
    for A, y in yarilar:
        s = A @ w
        esik = np.quantile(s, .95)
        sec = s >= esik
        out.append(y[sec].mean() if sec.sum() > 100 else -1)
    return min(out)


def rastgele():
    w = np.zeros(K_, np.float32)
    w[rg.choice(K_, rg.integers(6, 18), replace=False)] = 1
    return w * rg.choice([-1, 1, 1, 2], K_).astype(np.float32)


def mutasyon(w):
    w = w.copy()
    for i in rg.choice(K_, rg.integers(1, 4), replace=False):
        w[i] = rg.choice([-2, -1, 0, 0, 0, 1, 2])
    return w


eniyi = []
for ada in range(6):
    pop = sorted(((uygunluk(w), tuple(w)) for w in (rastgele() for _ in range(150))), reverse=True)[:50]
    for nesil in range(25):
        cocuk = []
        for _ in range(60):
            p, q = (np.array(pop[rg.integers(len(pop))][1], np.float32) for _ in range(2))
            w = mutasyon(np.where(rg.random(K_) < .5, p, q))
            cocuk.append((uygunluk(w), tuple(w)))
        pop = sorted(set(pop + cocuk), reverse=True)[:50]
    eniyi += pop[:4]
    print("ada", ada, "en iyi", round(pop[0][0] * 100, 2), flush=True)
eniyi.sort(reverse=True)
W = np.array([w for _, w in eniyi], np.float32)
print("denenen kombinasyon:", sayac)

# topluluk puanı: 24 en iyi kombinasyonun sıra ortalaması
top = np.zeros((T, N))
Mf = M.astype(np.float32)
for w in W:
    s = np.where(evren, Mf @ w, np.nan)
    top += np.nan_to_num(pd.DataFrame(s).rank(axis=1, pct=True).to_numpy())
P = np.where(evren, top / len(W), np.nan)


def kural(esik, iz, sure, xu_sart):
    tut = np.nan_to_num(P) >= esik
    if xu_sart:
        tut &= K.xu50ust[:, None]
    S = K.al_sinyali(tut)
    memo = {}
    def ex(t, j):
        if (t, j) not in memo:
            zirve, son = c[t, j], (T, cf[T - 1, j])
            for u in range(t + 1, T):
                v = c[u, j]
                if np.isnan(v):
                    continue
                zirve = max(zirve, v)
                if not b.tb[u, j] and ((iz and v < zirve - iz * b.a[u, j]) or (sure and u - t >= sure) or (xu_sart and not K.xu50ust[u])):
                    son = u, v
                    break
            memo[t, j] = son
        return memo[t, j]
    return S, ex


# çıkış ve eşik de yalnız 2012-2019'da seçilir
aday = []
for p in [(e, iz, s, xs) for e in (.85, .9, .95) for iz, s in ((3, 0), (4, 0), (0, 20), (0, 40), (3, 40)) for xs in (False, True)]:
    r = [K.olc(*kural(*p), a0, a1, nsira=10) for a0, a1 in ((2012, 2015), (2016, 2019))]
    aday.append((min(r[0]["para"] * (1 + r[0]["dusus"] / 100), r[1]["para"] * (1 + r[1]["dusus"] / 100)), p))
p = max(aday)[1]
print("seçilen (eşik, iz ATR, süre, XU şartı):", p)
print("\n--- SINAV ---")
for a0, a1 in ((2012, 2019), (2020, 2023), (2024, 2026), (2020, 2026)):
    for ad, (S, ex) in (("BİLEŞKE", kural(*p)), ("AlphaTrend-2", K.alpha(.5, "sma50", 3.0, "hacim+sma50"))):
        r = K.olc(S, ex, a0, a1)
        print(f"{ad:13s}{a0}-{a1}: 100bin->{r['para']:.0f} (kötü {r['kotu']:.0f}, iyi {r['iyi']:.0f}) düşüş {r['dusus']:.0f}% kazanan {r['kazanan']:.1f}/10 ort {r['ort']:+.1f}% sinyal {r['sinyal']}")
    s = x[(TARIH.year >= a0) & (TARIH.year <= a1)]
    print(f"XU100        {a0}-{a1}: 100bin->{s[-1] / s[0] * 100:.0f}")
w = W[0]
print("\nEn iyi tek kombinasyon:", {adlar[i]: int(w[i]) for i in np.flatnonzero(w)})
print("24 kombinasyonun ortak eğilimi:", {adlar[i]: round(float(W[:, i].mean()), 1) for i in np.argsort(-np.abs(W.mean(0)))[:20]})
