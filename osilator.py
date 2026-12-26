"""Eski aramada olmayan indikatörler: Fisher, DI/ADX, stokastik, StochRSI, VWMA, CCI, MFI, CMF, OBV, Supertrend, SAR, Aroon, Ichimoku, TSI, AO, HMA.
kullanım: python osilator.py <tohum> <saniye>   (seçim yalnız 2012-23; evren: 5 hisse hariç tümü)"""
import pickle, sys, time, itertools, warnings; warnings.filterwarnings("ignore")
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
import motor

motor.EVREN = motor.C.notna() & motor.C.shift(60).notna() & ~pd.Series(motor.C.columns.isin(["QNBTR", "QNBFK", "KENT", "KLNMA", "ISBTR"]), index=motor.C.columns)
motor.FIYAT = motor.FIYAT[:-1] + (motor.b2(motor.EVREN),)
import ara
from ara import *

DF = lambda a: pd.DataFrame(a, index=C.index, columns=C.columns)
rma = lambda x, n: x.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
rol = lambda x, n: x.rolling(n, min_periods=n)


def fisher(n):
    hl2 = (H + L) / 2
    lo, hi = rol(hl2, n).min(), rol(hl2, n).max()
    ham = ((hl2 - lo) / (hi - lo).replace(0, np.nan) - 0.5).to_numpy()
    v = np.zeros_like(ham); f = np.zeros_like(ham)
    for t in range(1, len(ham)):
        v[t] = np.clip(0.66 * np.nan_to_num(ham[t]) + 0.67 * v[t - 1], -0.999, 0.999)
        f[t] = 0.5 * np.log((1 + v[t]) / (1 - v[t])) + 0.5 * f[t - 1]
    return DF(np.where(np.isnan(ham), np.nan, f))


def dmi(n):
    up, dn = H.diff(), -L.diff()
    p = up.where((up > dn) & (up > 0), 0.0); m = dn.where((dn > up) & (dn > 0), 0.0)
    a = rma(motor.DF_TR, n)
    pdi, mdi = 100 * rma(p, n) / a, 100 * rma(m, n) / a
    return pdi, mdi, rma(100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan), n)


def stok(x, hi, lo, n, k=3, d=3):
    a, b = rol(lo, n).min(), rol(hi, n).max()
    K = rol(100 * (x - a) / (b - a).replace(0, np.nan), k).mean()
    return K, rol(K, d).mean()


def vwma(n):
    return rol(C * V, n).sum() / rol(V, n).sum().replace(0, np.nan)


def supertrend(n, k):
    a = rma(motor.DF_TR, n).to_numpy(); c = CF.to_numpy(); m = ((H + L) / 2).to_numpy()
    yon = np.zeros(c.shape, bool); ust = np.full(c.shape[1], np.inf); alt = np.full(c.shape[1], -np.inf)
    cur = np.zeros(c.shape[1], bool)
    for t in range(1, len(c)):
        u, l = m[t] + k * a[t], m[t] - k * a[t]
        cur = np.where(c[t] > ust, True, np.where(c[t] < alt, False, cur))
        u = np.where((u < ust) | (c[t - 1] > ust), u, ust)
        l = np.where((l > alt) | (c[t - 1] < alt), l, alt)
        ust = np.where(np.isnan(u), np.inf, u); alt = np.where(np.isnan(l), -np.inf, l)
        yon[t] = cur
    return DF(yon)


def sar(bas=0.02, art=0.02, tavan=0.2):
    h, l = H.to_numpy(), L.to_numpy(); T, N = h.shape
    yon = np.zeros((T, N), bool)
    for j in range(N):
        up, s, ep, af, ilk = True, np.nan, np.nan, bas, True
        pl = ph = None
        for t in range(T):
            if np.isnan(h[t, j]):
                continue
            if ilk:
                s, ep, ilk = l[t, j], h[t, j], False
            else:
                s = s + af * (ep - s)
                if up:
                    s = min(s, pl)
                    if l[t, j] < s:
                        up, s, ep, af = False, ep, l[t, j], bas
                    elif h[t, j] > ep:
                        ep, af = h[t, j], min(af + art, tavan)
                else:
                    s = max(s, ph)
                    if h[t, j] > s:
                        up, s, ep, af = True, ep, h[t, j], bas
                    elif l[t, j] < ep:
                        ep, af = l[t, j], min(af + art, tavan)
            yon[t, j] = up
            pl, ph = l[t, j], h[t, j]
    return DF(yon)


motor.DF_TR = DF(motor.tr) if isinstance(motor.tr, np.ndarray) else motor.tr
yeni_e, yeni_f, yeni_x = {}, {}, {}
r14, r2 = rsi(14), rsi(2)
dus = lambda a, b: (a < b) & (a.shift() >= (b.shift() if isinstance(b, pd.DataFrame) else b))

for n in (9, 21):
    f = fisher(n)
    yeni_e[f"fisher{n}_donus"] = kes(f, f.shift())
    yeni_e[f"fisher{n}_dipten"] = kes(f, f.shift()) & (f < -1)
    yeni_e[f"fisher{n}_sifir"] = kes(f, 0)
    yeni_f[f"fisher{n}_yukari"] = f > f.shift()
    yeni_x[f"fisher{n}_asagi"] = dus(f, f.shift()) & (f > 0)
for n in (7, 14):
    p, m, adx = dmi(n)
    yeni_e[f"di{n}_kesisim"] = kes(p, m)
    yeni_e[f"di{n}_kesisim_adx"] = kes(p, m) & (adx > 20)
    yeni_e[f"adx{n}_yukselis"] = kes(adx, 25) & (p > m)
    yeni_f[f"di{n}_pozitif"] = p > m
    yeni_f[f"adx{n}>25"] = adx > 25
    yeni_f[f"adx{n}<20"] = adx < 20
    yeni_x[f"di{n}_negatif"] = m > p
for ad, (K, D_) in (("stok", stok(CF, H, L, 14)), ("stok_hizli", stok(CF, H, L, 5)), ("srsi", stok(r14, r14, r14, 14))):
    for s in (20, 40):
        yeni_e[f"{ad}_kd{s}"] = kes(K, D_) & (K < s)
    yeni_e[f"{ad}_cik20"] = kes(K, 20)
    yeni_e[f"{ad}_guc80"] = kes(K, 80)
    yeni_f[f"{ad}_yukari"] = K > D_
    yeni_f[f"{ad}<30"] = K < 30
    yeni_x[f"{ad}_asagi"] = dus(K, D_) & (K > 70)
for n in (10, 20, 50):
    w = vwma(n)
    yeni_e[f"vwma{n}_kesisim"] = kes(C, w)
    yeni_f[f"vwma{n}_ustu"] = C > w
    yeni_x[f"vwma{n}_alti"] = C < w
for a, b in ((5, 20), (10, 30), (20, 50)):
    yeni_e[f"vwma{a}_{b}"] = kes(vwma(a), vwma(b))
yeni_f["vwma20>sma20"] = vwma(20) > sma(20)
for s in (30, 40, 50):
    yeni_e[f"rsi14_yukari{s}"] = kes(r14, s)
tp_ = (H + L + CF) / 3
cci = (tp_ - rol(tp_, 20).mean()) / (0.015 * rol(tp_, 20).std(ddof=0) * 1.2533)
mf = tp_ * V
mfi = 100 * rol(mf.where(tp_.diff() > 0, 0), 14).sum() / (rol(mf.where(tp_.diff() > 0, 0), 14).sum() + rol(mf.where(tp_.diff() < 0, 0), 14).sum())
cmf = rol(((2 * CF - H - L) / (H - L).replace(0, np.nan)).fillna(0) * V, 20).sum() / rol(V, 20).sum()
obv = (np.sign(CF.diff()).fillna(0) * V.fillna(0)).cumsum()
for s in (-100, 0, 100):
    yeni_e[f"cci{s}"] = kes(cci, s)
for s in (20, 50, 80):
    yeni_e[f"mfi{s}"] = kes(mfi, s)
yeni_e["cmf0"] = kes(cmf, 0); yeni_e["obv_kesisim"] = kes(obv, rol(obv, 20).mean())
yeni_f.update({"cci>0": cci > 0, "mfi>50": mfi > 50, "mfi<40": mfi < 40, "cmf>0": cmf > 0, "obv_yukari": obv > rol(obv, 20).mean()})
yeni_x.update({"cci_asagi100": dus(cci, 100), "mfi80": mfi > 80, "cmf_eksi": cmf < 0})
for n, k in ((10, 2), (10, 3), (20, 4)):
    s = supertrend(n, k).astype(bool)
    yeni_e[f"supertrend{n}_{k}"] = s & ~s.shift(1, fill_value=False)
    yeni_f[f"supertrend{n}_{k}_yukari"] = s
    yeni_x[f"supertrend{n}_{k}_asagi"] = ~s
s = sar()
yeni_e["sar_donus"] = s & ~s.shift(1, fill_value=False); yeni_f["sar_yukari"] = s; yeni_x["sar_asagi"] = ~s
for n in (14, 25):
    au = H.rolling(n + 1).apply(np.argmax, raw=True) / n * 100
    ad_ = L.rolling(n + 1).apply(np.argmin, raw=True) / n * 100
    yeni_e[f"aroon{n}"] = kes(au, ad_); yeni_f[f"aroon{n}_yukari"] = au > ad_
orta = lambda n: (rol(H, n).max() + rol(L, n).min()) / 2
tk, kj = orta(9), orta(26)
bulut = np.maximum((tk + kj) / 2, orta(52)).shift(26)
yeni_e["ichimoku_tk"] = kes(tk, kj); yeni_e["ichimoku_bulut"] = kes(C, bulut)
yeni_f["bulut_ustu"] = C > bulut; yeni_x["kijun_alti"] = C < kj
e_ = lambda x, n: x.ewm(span=n, adjust=False, min_periods=n).mean()
m_ = CF.diff()
tsi = 100 * e_(e_(m_, 25), 13) / e_(e_(m_.abs(), 25), 13)
ao = sma(5) * 0 + rol((H + L) / 2, 5).mean() - rol((H + L) / 2, 34).mean()
w_ = np.arange(1, 17.0)
wma = lambda x, n: x.rolling(n).apply(lambda a: a @ np.arange(1, n + 1) / (n * (n + 1) / 2), raw=True)
hma = wma(2 * wma(CF, 8) - wma(CF, 16), 4)
yeni_e["tsi_kesisim"] = kes(tsi, e_(tsi, 7)); yeni_e["ao_sifir"] = kes(ao, 0)
yeni_e["hma16_donus"] = (hma > hma.shift()) & (hma.shift() <= hma.shift(2))
yeni_f.update({"tsi>0": tsi > 0, "ao>0": ao > 0, "hma_yukari": hma > hma.shift()})
yeni_x["hma_asagi"] = hma < hma.shift()

YENI_E = list(yeni_e)
for k, v in yeni_e.items():
    E[k] = b2(v)
for k, v in yeni_f.items():
    ara.FILTRE[k] = b2(v)
for k, v in yeni_x.items():
    X[k] = b2(v)
ara.GEN[0], ara.GEN[1], ara.GEN[2], ara.GEN[5] = list(E), list(ara.FILTRE), list(ara.FILTRE), list(X)
GEN = ara.GEN


def aile(ad):
    for a in ("fisher", "di", "adx", "stok", "srsi", "vwma", "rsi", "gericekilme", "cci", "mfi", "cmf", "obv", "supertrend", "sar", "aroon",
              "ichimoku", "tsi", "ao", "hma", "macd", "bb", "sma", "ema", "kirilim", "hacim", "momentum"):
        if ad.startswith(a):
            return {"adx": "di", "gericekilme": "rsi"}.get(a, a)
    return ad


if __name__ == "__main__":
    rng = np.random.default_rng(int(sys.argv[1]))
    sure = float(sys.argv[2])

    def yap(e, f1="yok", f2_="yok", tr="yok", pz="yok", x="yok", tp=0, sl=0, iz=0, s=0, sk="hacim"):
        g = (e, f1, f2_, tr, pz, x, tp, sl, iz, s, sk)
        return tuple(GEN[i].index(v) for i, v in enumerate(g))

    cik = [dict(x="yok", tp=3, s=30), dict(x="yok", tp=3, sl=1.5, s=20), dict(x="sma5", tp=6, sl=1.5, s=15), dict(x="yok", iz=3),
           dict(x="vwma20_alti", s=40), dict(x="supertrend10_3_asagi", s=60), dict(x="yok", tp=2, s=40)]
    basla = [e for i, e in enumerate(YENI_E + [e for e in E if e.startswith(("rsi", "gericekilme"))]) if i % 2 == int(sys.argv[1]) % 2]
    nufus = [yap(e, f, tr=tr, pz=pz, **c) for e in basla for f in ara.FILTRE for tr in ("yok", "sma50") for pz in ("yok", "xu50") for c in cik]
    nufus = [nufus[i] for i in rng.permutation(len(nufus))]
    gorulen, bitis = {}, time.time() + sure
    with ThreadPoolExecutor(2) as havuz:
        while time.time() < bitis:
            yeni = [g for g in dict.fromkeys(nufus[:4000]) if g not in gorulen]
            gorulen.update(zip(yeni, havuz.map(ara.degerlendir, yeni)))
            nufus = nufus[4000:]
            if nufus:
                continue
            # her aileden en iyiler ayrı ayrı çoğaltılır, böylece tek aile havuzu ele geçirmez
            grup = {}
            for g in sorted(gorulen, key=lambda g: -gorulen[g][0]):
                L_ = grup.setdefault(aile(GEN[0][g[0]]), [])
                if len(L_) < 40:
                    L_.append(g)
            elit = [g for L_ in grup.values() for g in L_]
            while len(nufus) < 4000:
                a = elit[int(rng.integers(len(elit)))]; b = elit[int(rng.integers(len(elit)))]
                c = [a[i] if i == 0 or rng.random() < 0.5 else b[i] for i in range(len(GEN))]
                for i in range(len(GEN)):
                    if rng.random() < 0.12:
                        c[i] = int(rng.integers(len(GEN[i])))
                nufus.append(tuple(c))
    adlar = {tuple(GEN[i][v] for i, v in enumerate(g)): s for g, s in gorulen.items()}
    pickle.dump(adlar, open(f"/tmp/osil{sys.argv[1]}.pkl", "wb"))
    print("denenen", len(adlar))
