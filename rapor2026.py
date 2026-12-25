"""2026: 100.000 TL, iki ayrı 50.000'lik kasa, RSI30+hacim, 2 ATR kâr al / 3 ATR zarar kes."""
from motor import *

ham = pano("close")
mc = pd.read_csv("data/piyasa_degeri.csv").set_index("sembol").piyasa_degeri.reindex(C.columns)
PD_ = ham.ffill() / ham.ffill().iloc[-1] * mc          # geçmiş piyasa değeri (yaklaşık)
evren = (PD_.rank(axis=1, ascending=False) <= 100) & C.notna()
sinyal = (kes(rsi(14), 30) & (V > V.rolling(20).mean()) & evren).to_numpy(bool)
c, o, h, l, a, pdg = (x.to_numpy() for x in (C, O, H, L, ATR, PD_))
cf, tb, tv = CF.to_numpy(), TABAN.to_numpy(bool), TAVAN.to_numpy(bool)


def islem_sonu(t, j):
    """(çıkış günü ya da None, getiri, en derin düşüş)"""
    hed, stp, dip = c[t, j] + 2 * a[t, j], c[t, j] - 3 * a[t, j], 0.0
    for u in range(t + 1, len(C)):
        if np.isnan(c[u, j]):
            continue
        dip = min(dip, l[u, j] / c[t, j] - 1)
        if h[u, j] >= hed:
            return u, max(o[u, j], hed) / c[t, j] - 1, dip
        if c[u, j] <= stp and not tb[u, j]:
            return u, c[u, j] / c[t, j] - 1, dip
    return None, cf[-1, j] / c[t, j] - 1, dip


def calistir(haber):
    kasa = [50000.0, 50000.0]
    acik = [None, None]
    islemler = []
    for t in range(gun_no("2026-01-01"), len(C)):
        cikan = set()
        for k in (0, 1):
            if acik[k] and acik[k][1] == t:
                j, _, r = acik[k]
                kasa[k] *= 1 + r
                cikan.add(j)
                acik[k] = None
        adaylar = sorted((j for j in np.flatnonzero(sinyal[t]) if not tv[t, j]), key=lambda j: -pdg[t, j])
        for j in adaylar:
            bos = [k for k in (0, 1) if acik[k] is None]
            if not bos:
                break
            if j in cikan or any(p and p[0] == j for p in acik):
                continue
            u, r, dip = islem_sonu(t, j)
            if haber and min(r, dip) <= -0.20:
                continue
            acik[bos[0]] = (j, u if u is not None else -1, r)
            islemler.append((bos[0] + 1, SEMBOL[j], TARIH[t], TARIH[u] if u is not None else None, r, dip, kasa[bos[0]] * r))
    deger = [kasa[k] * (1 + acik[k][2]) if acik[k] else kasa[k] for k in (0, 1)]
    return deger, islemler


if __name__ == "__main__":
    print("son veri", TARIH[-1].date(), "sinyal sayisi", int(sinyal[gun_no("2026-01-01"):].sum()),
          "XU100", round((XU.iloc[-1] / XU[:"2025-12-31"].iloc[-1] - 1) * 100, 1))
    for haber in (False, True):
        deger, isl = calistir(haber)
        r = np.array([x[4] for x in isl])
        print(f"\n== {'haber filtresi (kusursuz)' if haber else 'filtresiz'}: kasa1 {deger[0]:,.0f} kasa2 {deger[1]:,.0f} toplam {sum(deger):,.0f} | islem {len(isl)} kazanan {(r > 0).sum()}")
        for k, s, g, c_, r_, dip, tl in isl:
            print(k, s, g.strftime("%d.%m"), c_.strftime("%d.%m") if c_ is not None else "açık", f"{r_ * 100:+.1f}% dip {dip * 100:.0f}% {tl:+,.0f}")
