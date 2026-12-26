"""Follow Line (KivancOzbilgic): Bollinger(21, dev) kırılımı + ATR(5) filtresiyle ilerleyen çizgi."""
import itertools, time
from kivanc import *


def follow(dev=1.0, atr_ac=True, bb=21, n=5):
    cc = pd.DataFrame(c)
    ort, std = cc.rolling(bb).mean().to_numpy(), cc.rolling(bb).std(ddof=0).to_numpy()
    atr = pd.DataFrame(TR).ewm(alpha=1 / n, adjust=False, min_periods=n).mean().to_numpy()
    cizgi = np.full(c.shape[1], np.nan); yon = np.zeros(c.shape[1], np.int8)
    al = np.zeros(c.shape, bool); sat = al.copy(); durum = al.copy()
    for t in range(len(c)):
        s = np.where(c[t] > ort[t] + dev * std[t], 1, np.where(c[t] < ort[t] - dev * std[t], -1, 0))
        alt = l[t] - (atr[t] if atr_ac else 0); ust = h[t] + (atr[t] if atr_ac else 0)
        yeni = np.where(s == 1, np.fmax(alt, cizgi), np.where(s == -1, np.fmin(ust, cizgi), cizgi))
        d = np.where(yeni > cizgi, 1, np.where(yeni < cizgi, -1, yon))
        al[t] = (d == 1) & (yon == -1); sat[t] = (d == -1) & (yon == 1)
        cizgi, yon, durum[t] = yeni, d, d == 1
    return al, sat, durum


AY = [(1.0, True), (1.5, True), (2.0, True), (1.0, False), (1.5, False), (2.0, False)]
for p in AY:
    al, sat, durum = follow(*p)
    S["FL", p] = (b2(DF(al & gecerli)), b2(DF(sat)), b2(DF(durum)))


def islem_basi(g):
    """Tüm sinyaller (hisse başına üst üste binmeden): her dönemde ortalama getiri % ve kazanma %."""
    ad, p, f1, f2_, pz, ck, sk = g
    al, sat, _ = S[ad, p]
    kendi, tp, sl, iz, sure = CIKIS[ck]
    E = al & FIL[f1] & FIL[f2_] & PIYASA[pz][:, None] & motor.EVREN.to_numpy()
    ATR_ = motor.ATR.to_numpy()
    out = []
    for a, b in [(T0, gun_no("2020-01-01")), (gun_no("2020-01-01"), T1)] + D[1:]:
        g_ = []
        for j in np.flatnonzero(E[a:b].any(0)):
            son = -1
            for t in np.flatnonzero(E[a:b, j]) + a:
                if t <= son or np.isnan(c[t, j]):
                    continue
                al_, at, tepe = c[t, j], ATR_[t, j], c[t, j]
                son, px = b, c[b - 1, j]
                for u in range(t + 1, b):
                    if tp and h[u, j] >= al_ + tp * at:
                        son, px = u, max(O.to_numpy()[u, j], al_ + tp * at) if False else al_ + tp * at
                        break
                    v = c[u, j]; tepe = max(tepe, v)
                    if (kendi and sat[u, j]) or (sl and v <= al_ - sl * at) or (iz and v <= tepe - iz * ATR_[u, j]) or (sure and u - t >= sure):
                        son, px = u, v
                        break
                g_.append(px / al_ - 1)
        g_ = np.array(g_)
        out.append(f"{g_.mean() * 100:.1f}/{(g_ > 0).mean() * 100:.0f}")
    return " | ".join(out)


print("A) kendi al/sat | portföy 2012-23 | 2024-25 | 2026 ; işlem başı ort%/kazanma% 12-19 | 20-23 | 24-25 | 26")
for p in AY[:4]:
    g = ("FL", p, "yok", "yok", "yok", "kendi sinyali", "sakin")
    print(p, fmt(olc(g)), ";", islem_basi(g))
t = time.time()
hepsi = [("FL", p, a, b, pz, ck, sk) for p, (a, b), pz, ck, sk in itertools.product(AY, itertools.combinations(FIL, 2), PIYASA, CIKIS, SKOR)]
with ThreadPoolExecutor(2) as havuz:
    puan = list(havuz.map(deger, hepsi, chunksize=50))
print("B) denenen", len(puan), "en iyi 3 (farklı çıkış):")
gor = set()
for i in np.argsort(puan)[::-1]:
    g = hepsi[i]
    if g[5] in gor:
        continue
    gor.add(g[5])
    print(g[1:], "\n   ", fmt(olc(g)), "; ertesi açılış 2026", round(olc(g, acilis=True)[2][0]), ";", islem_basi(g))
    if len(gor) == 3:
        break
