"""Kullanıcının RSI30-VOL stratejisi (günlük): M2'li / M2'siz ve ek kurallar. 2 pozisyon, ilk 100, maliyet 0."""
from varyant import *

l = f(L)
rs = rsi(14)
va = V.rolling(20).mean()
m1 = kes(rs, 30) & (C >= O) & (V > va)
yesil = f((C >= O) & (V > va)).astype(bool)
M1 = (m1 & EVREN).to_numpy(bool)
M1hac_yok = (kes(rs, 30) & EVREN).to_numpy(bool)
orta = f(sma(20))
ustbugun = f(sma(20) + 2 * C.rolling(20).std(ddof=0))
ust = np.vstack([np.full(C.shape[1], np.nan), ustbugun[:-1]])
puan = f((V / va).fillna(0))
xu200 = (XU > XU.rolling(200).mean()).to_numpy()


def sinyaller(t, mod, S):
    """t gününün kapanışında oluşan (hisse, limit fiyatı, ATR hedefi)."""
    if mod == "m2":
        for j in np.flatnonzero(S[t - 1]):
            hedef = c[t - 1, j] + 2 * atr[t - 1, j]
            if yesil[t, j] and h[t, j] < hedef and c[t, j] < ustbugun[t, j]:
                yield j, c[t, j], hedef
    else:
        for j in np.flatnonzero(S[t]):
            yield j, c[t, j], c[t, j] + 2 * atr[t, j]


def portfoy(a, b, mod="m1", S=M1, stop=0, azami=0, piyasa=False, tekrar=True, K=2):
    nakit, poz, bekleyen, egri, islem = 1.0, {}, {}, [], []

    def al(j, fiyat, hedef, t):
        nonlocal nakit
        ozk = nakit + sum(p[0] * cf[t, k] for k, p in poz.items())
        tutar = min(nakit, ozk / K)
        if tutar > 1e-9:
            poz[j] = (tutar / fiyat, fiyat, hedef, t)
            nakit -= tutar

    for t in range(a, b):
        for j, (adet, alis, hedef, gun) in list(poz.items()):
            if t == gun or np.isnan(c[t, j]):
                continue
            tp = np.nanmin([hedef, ust[t, j]])
            fiyat, kar = None, False
            if h[t, j] >= tp:
                fiyat, kar = max(o[t, j], tp), True
            elif ((stop and c[t, j] <= alis * (1 - stop)) or (azami and t - gun >= azami)) and not taban[t, j]:
                fiyat = c[t, j]
            if fiyat is not None:
                nakit += adet * fiyat
                islem.append((fiyat / alis - 1, t - gun))
                del poz[j]
                if tekrar and kar and fiyat >= hedef and h[t, j] < ust[t, j]:
                    bekleyen[j] = (alis, hedef, t)
        for j, (px, hedef, gun) in list(bekleyen.items()):
            if t == gun or np.isnan(c[t, j]):
                continue
            if l[t, j] <= px and len(poz) < K and j not in poz:
                al(j, min(o[t, j], px), hedef, t)
                del bekleyen[j]
            elif h[t, j] >= ust[t, j]:
                del bekleyen[j]
        if not piyasa or xu200[t]:
            for j, px, hedef in sorted(sinyaller(t, mod, S), key=lambda x: -puan[t, x[0]]):
                if j in poz:
                    continue
                if mod == "m1":
                    if len(poz) < K and not tavan[t, j]:
                        al(j, c[t, j], hedef, t)
                else:
                    bekleyen[j] = (px, hedef, t)
        egri.append(nakit + sum(p[0] * cf[t, k] for k, p in poz.items()))
    acik = [cf[b - 1, j] / p[1] - 1 for j, p in poz.items()]
    return np.array(egri), np.array(islem).reshape(-1, 2), acik


def satir(ad, **kw):
    s = f"{ad:30s}"
    for et, a, b in DONEM:
        e, r, acik = portfoy(a, b, **kw)
        cagr, dd = ozet(e, 0, b - a)
        get = e[-1] - 1 if et == "2026" else cagr
        s += f"| {get * 100:4.0f} {dd * 100:4.0f} {100 * (r[:, 0] > 0).mean():3.0f} {len(r):4d} enkötü{100 * min(list(r[:, 0]) + acik):4.0f} "
    print(s, flush=True)


def tek_tek(ad, mod, S=M1):
    """Her sinyal ayrı işlem; kapanmayanlar son fiyatla."""
    for et, a, b in DONEM:
        rr, sure = [], []
        for t in range(a, b - 1):
            for j, px, hedef in sinyaller(t, mod, S):
                giris, alis = (t, c[t, j]) if mod == "m1" else (None, None)
                for u in range(t + 1, len(C)):
                    if np.isnan(c[u, j]):
                        continue
                    if giris is None:
                        if l[u, j] <= px:
                            giris, alis = u, min(o[u, j], px)
                        elif h[u, j] >= ust[u, j]:
                            break
                        continue
                    tp = np.nanmin([hedef, ust[u, j]])
                    if h[u, j] >= tp:
                        rr.append(max(o[u, j], tp) / alis - 1); sure.append(u - giris); break
                else:
                    if giris is not None:
                        rr.append(cf[-1, j] / alis - 1); sure.append(len(C) - 1 - giris)
        r = np.array(rr)
        print(f"{ad} {et}: {len(r)} işlem, kazanan %{100 * (r > 0).mean():.0f}, ort %{100 * r.mean():.2f}, medyan gün {np.median(sure):.0f}, en kötü %{100 * r.min():.0f}, -%15'ten kötü: {100 * (r < -0.15).mean():.0f}%")


if __name__ == "__main__":
    tek_tek("M2'li ", "m2")
    tek_tek("M2'siz", "m1")
    print("\nPortföy: getiri(2026 toplam, diğerleri yıllık) düşüş kazanan işlem en-kötü(açık dahil)")
    satir("M2'li (senin kodun)", mod="m2")
    satir("M2'siz")
    satir("M2'siz, hacim şartsız", S=M1hac_yok)
    for s in (0.08, 0.15):
        satir(f"M2'siz, stop %{s * 100:.0f} (kapanış)", stop=s)
    for n in (10, 20, 40):
        satir(f"M2'siz, en çok {n} gün tut", azami=n)
    satir("M2'siz, XU100>SMA200", piyasa=True)
    satir("M2'siz, tekrar giriş yok", tekrar=False)
    satir("M2'li, en çok 20 gün", mod="m2", azami=20)
