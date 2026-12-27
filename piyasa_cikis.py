"""Ağır kayıpların çoğu endeks düşüşünde: endeks bozulunca çıkmak işe yarar mı?"""
import numpy as np, pandas as pd
import basabas as b
from motor import TARIH, XU

x = XU.to_numpy()
s50 = XU.rolling(50).mean().to_numpy()
KURAL = {"yok (şimdiki)": np.zeros(b.T, bool), "XU100 < SMA50": x < s50, "XU100 < SMA50'nin %3 altı": x < .97 * s50,
         "XU100 5 günde -%7": (XU / XU.shift(5) - 1).to_numpy() < -.07}
for ad in ("T2", "RSI30"):
    S = b.SIG[ad] & b.evren & ~b.tv & ~np.isnan(b.a)
    print(f"\n{ad}: işlem ort% / %15+ kayıp oranı / 2 kasa yıllık, en büyük düşüş")
    for kad, cik in KURAL.items():
        def ex(t, j, cik=cik):
            son, px = b.cikis(t, j, b.AYAR[ad], 0, "-")
            for u in range(t + 1, min(son, b.T)):
                if cik[u] and not np.isnan(b.c[u, j]) and not b.tb[u, j]:
                    return u, b.c[u, j]
            return son, px
        s = f"{kad:28s}"
        for n, a, z in b.D:
            g = []
            for j in np.flatnonzero(S[a:z].any(0)):
                son = -1
                for t in np.flatnonzero(S[a:z, j]) + a:
                    if t > son:
                        son, px = ex(t, j)
                        g.append(px / b.c[t, j] - 1)
            g = np.array(g)
            p = b.portfoy(S, b.PUAN[ad], ex, a, z)
            s += f"| {n}: {g.mean()*100:.1f} / {(g <= -.15).mean()*100:.0f} / {p[0]:.0f},{p[1]:.0f} "
        print(s, flush=True)
