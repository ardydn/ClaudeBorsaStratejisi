"""RSI30 ve T2 (Pine kuralları) 1 saatlik mumlarda, 2026. İki ayrı kasa, sinyal mumunun kapanışında işlem."""
import numpy as np, pandas as pd

d = pd.read_parquet("data/saatlik.parquet")
x = d[d.sembol == "XU100"].set_index("zaman").sort_index()
Z = x.index
pano = lambda a: d[d.sembol != "XU100"].pivot(index="zaman", columns="sembol", values=a).reindex(Z).astype(float)
C, O, H, L, V = (pano(a) for a in ["close", "open", "high", "low", "volume"])
S_ = np.array(C.columns)
oran = C / C.ffill().shift()
kat = oran.where((oran - 1).abs() > 0.25, 1.0).fillna(1.0)
carpan = kat[::-1].cumprod()[::-1].shift(-1).fillna(1.0)
C, O, H, L, V = C * carpan, O * carpan, H * carpan, L * carpan, V / carpan
# göstergeler her hissenin kendi mumlarıyla (TradingView gibi)
al_r = np.zeros(C.shape, bool); al_t = al_r.copy()
ATR = np.full(C.shape, np.nan); BB = ATR.copy(); MOM = ATR.copy()
for j, s in enumerate(S_):
    m = C[s].notna().to_numpy()
    if m.sum() < 60:
        continue
    c, h, l, v = (a[s][m].reset_index(drop=True) for a in (C, H, L, V))
    pc = c.shift()
    tr = np.maximum(h - l, np.maximum((h - pc).abs(), (l - pc).abs()))
    ATR[m, j] = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    f = c.diff()
    r = 100 - 100 / (1 + f.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
                     / (-f.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean())
    hac = v > v.rolling(20).mean()
    a5, a20 = c.rolling(5).mean(), c.rolling(20).mean()
    al_r[m, j] = (r > 30) & (r.shift() <= 30) & hac
    al_t[m, j] = (a5 > a20) & (a5.shift() <= a20.shift()) & hac
    BB[m, j] = (a20 + 2 * c.rolling(20).std(ddof=0)).shift()
    MOM[m, j] = (c / c.shift(120) - 1).fillna(-9)
# XU100 şartı günlük (request.security gibi: gün bitmeden önceki günün değeri)
gun = Z.normalize()
gx = pd.read_parquet("data/gunluk.parquet"); gx = gx[gx.sembol == "XU100"].set_index("tarih").close.sort_index()
kapanis = pd.Series(x.close.to_numpy(), index=gun).groupby(level=0).last()
gx = pd.concat([gx[gx.index < kapanis.index[0]], kapanis])
ust = gx > gx.rolling(50).mean()
son = np.r_[gun[1:] != gun[:-1], True]
xu_ok = np.where(son, ust.reindex(gun).to_numpy(bool), ust.shift(fill_value=False).reindex(gun).to_numpy(bool))
al_t &= xu_ok[:, None]
# tavan/taban: önceki günün kapanışına göre
gk = C.ffill().groupby(gun).last().shift().reindex(gun).to_numpy()
CF = C.ffill().to_numpy(); c, o, h = C.to_numpy(), O.to_numpy(), H.to_numpy()
tavan, taban = c >= gk * 1.093, c <= gk * 0.907
ele = ~np.isin(S_, ["QNBTR", "QNBFK", "KENT", "KLNMA", "ISBTR"])
mc = pd.read_csv("data/piyasa_degeri.csv").drop_duplicates("sembol").set_index("sembol").piyasa_degeri.reindex(S_).fillna(0).to_numpy()
T = len(Z); t0 = int(Z.searchsorted(pd.Timestamp("2026-01-01")))


def cikis(t, j, tp, bant, sl, sure):
    al, at = c[t, j], ATR[t, j]
    for u in range(t + 1, T):
        if np.isnan(c[u, j]):
            continue
        hed = al + tp * at
        if bant and not np.isnan(BB[u, j]):
            hed = min(hed, BB[u, j])
        if h[u, j] >= hed:
            return u, max(o[u, j], hed)
        if not taban[u, j] and ((sl and c[u, j] <= al - sl * at) or (sure and np.sum(~np.isnan(c[t + 1:u + 1, j])) >= sure)):
            return u, c[u, j]
    return T, CF[T - 1, j]


def calis(sig, puan, ayar, maliyet=0.0):
    E = sig & ele[None, :] & ~tavan & ~np.isnan(ATR)
    memo = {}

    def ex(t, j):
        if (t, j) not in memo:
            memo[t, j] = cikis(t, j, *ayar)
        return memo[t, j]
    nakit, poz, egri, g = [.5, .5], [None, None], [], []
    for t in range(t0, T):
        satilan = set()
        for k in range(2):
            if poz[k] and poz[k][1] == t:
                j, _, adet, px, alis = poz[k]
                nakit[k] = adet * px * (1 - maliyet); g.append(px / alis - 1 - maliyet)
                satilan.add(j); poz[k] = None
        if None in poz:
            ad = np.flatnonzero(E[t])
            for j in ad[np.argsort(-puan[t, ad])]:
                if None not in poz:
                    break
                if j in satilan or any(p and p[0] == j for p in poz):
                    continue
                k = poz.index(None)
                u, px = ex(t, j)
                poz[k] = (j, u, nakit[k] / c[t, j], px, c[t, j]); nakit[k] = 0
        egri.append(sum(nakit) + sum(p[2] * CF[t, p[0]] for p in poz if p))
    e = np.array(egri)
    return (e[-1] - 1) * 100, (e / np.maximum.accumulate(np.maximum(e, 1)) - 1).min() * 100, len(g), np.mean(np.array(g) > 0) * 100, ex


def tum_sinyal(sig, ex):
    E = sig & ele[None, :] & ~tavan & ~np.isnan(ATR)
    g = []
    for j in range(len(S_)):
        son_ = -1
        for t in np.flatnonzero(E[t0:, j]) + t0:
            if t > son_:
                son_, px = ex(t, j)
                g.append(px / c[t, j] - 1)
    g = np.array(g)
    return g.mean() * 100, (g > 0).mean() * 100, len(g)


print("veri", Z[0], "->", Z[-1], "| mum/gün", round(T / gun.nunique(), 1), "| hisse", int((C.iloc[t0:].notna().sum() > 100).sum()))
rg = np.random.default_rng
for ad, sig, puan, ayarlar in (
        ("RSI30", al_r, np.broadcast_to(mc, C.shape), [("senin: 2ATR+bant, stopsuz", (2, True, 0, 0)), ("bant takip+3ATR stop", (2, True, 3, 0)),
                                                        ("bant kapalı, stopsuz", (2, False, 0, 0)), ("bant kapalı+3ATR stop", (2, False, 3, 0))]),
        ("T2", al_t, MOM, [("3ATR/1.5ATR stop/20 mum", (3, False, 1.5, 20)), ("3ATR/1.5ATR stop/180 mum", (3, False, 1.5, 180)),
                           ("senin: stopsuz, 30 mum", (3, False, 0, 30)), ("stopsuz, 270 mum", (3, False, 0, 270))])):
    print(f"\n{ad}: toplam 2026 getirisi%, en büyük düşüş%, işlem, kazanan% | %0.2 ve %0.4 maliyetle | rastgele sıra | tüm sinyaller işlem başı%/kazanan%/adet")
    for et, ay in ayarlar:
        a = calis(sig, puan, ay)
        m2, m4 = calis(sig, puan, ay, .002)[0], calis(sig, puan, ay, .004)[0]
        r = np.median([calis(sig, rg(k).random(C.shape), ay)[:2] for k in range(15)], axis=0)
        ts = tum_sinyal(sig, a[4])
        print(f"{et:28s} {a[0]:.0f},{a[1]:.0f},{a[2]},{a[3]:.0f} | {m2:.0f}, {m4:.0f} | r {r[0]:.0f},{r[1]:.0f} | {ts[0]:.2f}/{ts[1]:.0f}/{ts[2]}")
print("XU100 2026 %", round((x.close.iloc[-1] / x.close.iloc[t0 - 1] - 1) * 100))
