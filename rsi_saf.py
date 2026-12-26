"""Yalnız RSI(14) 30'u yukarı keser + ek şartlar + çıkışlar. Ölçü: işlem getirisi - aynı günlerde eşit ağırlıklı piyasa (fazla getiri)."""
import itertools, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from numba import njit
import motor
from motor import C, CF, O, H, L, V, ATR, XU, SEMBOL, TABAN, TAVAN, rsi, gun_no

evren = C.notna() & C.shift(60).notna() & ~pd.Series(C.columns.isin(["QNBTR", "QNBFK", "KENT", "KLNMA", "ISBTR"]), index=C.columns)
r = rsi(14)
kes = (r > 30) & (r.shift() <= 30)
sig = kes & evren & ~TAVAN
va = V.rolling(20).mean(); s50, s200 = C.rolling(50).mean(), C.rolling(200).mean()
TL = (C * V).rolling(60, min_periods=40).median().shift().rank(axis=1, pct=True)
vol = (CF / CF.shift() - 1).rolling(20).std().rank(axis=1, pct=True)
hr = r.resample("W-FRI").last(); 
hf = C.resample("W-FRI").last(); fk = hf.diff()
hr = 100 - 100 / (1 + fk.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / (-fk.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean())
hr = hr.shift().reindex(C.index, method="ffill")  # tamamlanmış son hafta
alt30 = (r < 30).astype(float)
pan = ((r < 30) & evren).sum(axis=1) / evren.sum(axis=1)
xs50, xs200 = XU.rolling(50).mean(), XU.rolling(200).mean()
xf = XU.diff(); xr = 100 - 100 / (1 + xf.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean() / (-xf.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean())
gunluk = lambda s: pd.DataFrame(np.repeat(s.to_numpy()[:, None], C.shape[1], 1), index=C.index, columns=C.columns)
dusus = CF / CF.shift(20) - 1
zirve = CF / H.rolling(250, min_periods=100).max() - 1
uyum = (L.rolling(10).min() < L.shift(10).rolling(30).min()) & (r.rolling(10).min() > r.shift(10).rolling(30).min())
SART = {
    "RSI son 10 günde <20": r.rolling(10).min() < 20, "RSI dibi 25-30": r.rolling(10).min() >= 25, "30 altında ≥5 gün": alt30.rolling(10).sum() >= 5,
    "30 altında 1-2 gün": alt30.rolling(10).sum() <= 2, "pozitif uyumsuzluk": uyum, "20 günde ikinci kesişim": kes.shift().rolling(20).sum() >= 1,
    "60 günde ilk kesişim": kes.shift().rolling(60).sum() == 0, "RSI günde >5 sıçradı": r - r.shift() > 5, "haftalık RSI>40": hr > 40, "haftalık RSI<35": hr < 35,
    "hacim>VA20": V > va, "hacim>2xVA": V > 2 * va, "hacim<VA20": V < va, "yeşil mum": C > O, "kapanış üst üçte birde": (C - L) > (2 / 3) * (H - L),
    "dünkü tepeyi aştı": C > H.shift(), "SMA200 üstü": C > s200, "SMA200 altı": C < s200, "SMA200 yükseliyor": s200 > s200.shift(20),
    "20 günde >%20 düştü": dusus < -0.20, "20 günde <%10 düştü": dusus > -0.10, "zirveden >%40 uzak": zirve < -0.40, "zirveye <%25": zirve > -0.25,
    "20 günde taban yok": TABAN.rolling(20).sum() == 0, "likit %30": TL > 0.7, "sığ %30": TL < 0.3, "oynaklık düşük": vol < 0.4, "oynaklık yüksek": vol > 0.6,
    "XU>SMA50": gunluk(XU > xs50), "XU<SMA50": gunluk(XU < xs50), "XU>SMA200": gunluk(XU > xs200), "XU RSI<40": gunluk(xr < 40), "XU RSI>50": gunluk(xr > 50),
    "piyasada panik (hisselerin >%15'i <30)": gunluk(pan > 0.15), "panik yok (<%5)": gunluk(pan < 0.05),
}
c, cf, o, h, a, tb, rv = (np.ascontiguousarray(x.to_numpy()) for x in (C, CF, O, H, ATR, TABAN, r))
# eşit ağırlıklı piyasa endeksi
ew = np.cumprod(1 + np.nan_to_num((CF / CF.shift() - 1).where(evren).clip(-0.25, 0.25).mean(axis=1).to_numpy()))


@njit(cache=False)
def cikis(tg, hs, tp, sl, iz, sure, rs):
    n = len(tg); px = np.zeros(n); xg = np.zeros(n, np.int64); T = c.shape[0]
    for i in range(n):
        t, j = tg[i], hs[i]; al = c[t, j]; at = a[t, j]; tepe = al
        px[i] = cf[T - 1, j]; xg[i] = T - 1
        for u in range(t + 1, T):
            if np.isnan(c[u, j]):
                continue
            if tp > 0 and h[u, j] >= al + tp * at:
                px[i] = max(o[u, j], al + tp * at); xg[i] = u; break
            v = c[u, j]; tepe = max(tepe, v)
            if not tb[u, j] and ((sl > 0 and v <= al - sl * at) or (iz > 0 and v <= tepe - iz * a[u, j]) or (sure > 0 and u - t >= sure)
                                 or (rs > 0 and rv[u, j] >= rs)):
                px[i] = v; xg[i] = u; break
    return px, xg


tg, hs = np.nonzero(sig.to_numpy(bool) & ~np.isnan(a) & (np.arange(len(C))[:, None] >= gun_no("2012-01-01")))
tg, hs = tg.astype(np.int64), hs.astype(np.int64)
M = np.stack([SART[k].to_numpy(bool)[tg, hs] for k in SART])
CIK = {}
for tp, sl, sure in itertools.product((0, 2, 3, 4, 6), (0, 2, 3), (5, 10, 20, 40, 60)):
    CIK[f"hedef {tp or '-'} ATR, stop {sl or '-'} ATR, {sure} gün"] = (tp, sl, 0, sure, 0)
for rs, sl, sure in itertools.product((45, 55, 70), (0, 3), (20, 60)):
    CIK[f"RSI {rs} olunca sat, stop {sl or '-'} ATR, {sure} gün"] = (0, sl, 0, sure, rs)
for iz, sure in itertools.product((2, 3, 5), (20, 60)):
    CIK[f"izleyen {iz} ATR, {sure} gün"] = (0, 0, iz, sure, 0)
yil = lambda y: gun_no(f"{y}-01-01")
DON = [(yil(2012), yil(2016)), (yil(2016), yil(2020)), (yil(2020), yil(2024)), (yil(2024), yil(2026)), (yil(2026), len(C))]
P = [(tg >= x) & (tg < y) for x, y in DON]
kombi = [()] + [k for n in (1, 2, 3) for k in itertools.combinations(range(len(M)), n)]
mask = np.stack([np.logical_and.reduce(M[list(k)]) if k else np.ones(len(tg), bool) for k in kombi]).astype(np.float32)
say = np.stack([mask @ p.astype(np.float32) for p in P], 1)
uygun = (say[:, :3] >= 100).all(1)
kombi = [k for k, u in zip(kombi, uygun) if u]; mask = mask[uygun]; say = say[uygun]
ORT = np.zeros((len(CIK), len(kombi), 5))
for e, ay in enumerate(CIK.values()):
    px, xg = cikis(tg, hs, *ay)
    faz = np.clip(px / c[tg, hs] - 1, -0.9, 3) - (ew[xg] / ew[tg] - 1)
    ORT[e] = np.stack([mask @ (faz * p).astype(np.float32) for p in P], 1) / np.maximum(say, 1)
ad = list(SART); cad = list(CIK)
tanim = lambda k: " + ".join(ad[i] for i in k) or "(şartsız)"
skor = ORT[:, :, :3].min(axis=2)
sira = np.argsort(-skor, axis=None)
print(f"sinyal {len(tg)} | denenen {skor.size} (şart kombinasyonu {len(kombi)} x çıkış {len(CIK)})")
ilk = [np.unravel_index(i, skor.shape) for i in sira[:200]]
O3 = np.array([ORT[e, k] for e, k in ilk])
print("ilk 200'ün medyan fazla getirisi% (12-15,16-19,20-23 | 24-25, 26):", np.round(np.median(O3, 0) * 100, 1), "| 24-25'te artıda %", round((O3[:, 3] > 0).mean() * 100), "26'da", round((O3[:, 4] > 0).mean() * 100), "ikisinde", round(((O3[:, 3] > 0) & (O3[:, 4] > 0)).mean() * 100))
e0 = cad.index("hedef 2 ATR, stop - ATR, 40 gün")
print("şartsız RSI30 (2ATR, 40 gün):", np.round(ORT[e0, kombi.index(())] * 100, 1))
print("şartsızın en iyi çıkışı:", cad[int(np.argmax(skor[:, kombi.index(())]))], np.round(ORT[int(np.argmax(skor[:, kombi.index(())])), kombi.index(())] * 100, 1))
print("\nTek şartın katkısı (tüm çıkışların medyanı, fazla getiri farkı puan; 2012-23 | 2024-26):")
i0 = kombi.index(())
fark = {ad[k[0]]: (np.median(ORT[:, i, :3] - ORT[:, i0, :3]) * 100, np.median(ORT[:, i, 3:] - ORT[:, i0, 3:]) * 100) for i, k in enumerate(kombi) if len(k) == 1}
for k, v in sorted(fark.items(), key=lambda t: -min(t[1]))[:8]:
    print(f"  {k:40s} {v[0]:+.1f} | {v[1]:+.1f}")
gor, sec = set(), []
for e, k in ilk:
    if not (set(kombi[k]) & gor):
        sec.append((e, k)); gor |= set(kombi[k])
    if len(sec) == 6:
        break
print("\nEn iyi 6 (birbirinden farklı) | fazla getiri% 12-15,16-19,20-23 | 24-25, 26 | işlem sayısı (5 dönem)")
for e, k in sec:
    print(f"{tanim(kombi[k])} || {cad[e]} ||", np.round(ORT[e, k] * 100, 1), say[k].astype(int))
np.save("/tmp/rsi_saf_sec.npy", np.array([(cad[e], "|".join(ad[i] for i in kombi[k])) for e, k in sec]))
