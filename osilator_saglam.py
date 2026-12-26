import numpy as np
from osilator import *
A = {"aroon": ['aroon25', 'zirveye_yakin', 'sma100_yukseliyor', 'sma50', 'xu50', 'vwma10_alti', 3, 6, 0, 30, 'sakin'],
     "sar": ['sar_donus', 'vwma20>sma20', 'zirveye_yakin', 'sma200', 'xu50', 'sma5', 4, 1.5, 5, 40, 'sakin'],
     "vwma": ['vwma5_20', 'zirveye_yakin', 'yok', 'sma50', 'xu50', 'sma20', 3, 2, 7, 15, 'hacim']}
D = [(T0, T1), (gun_no("2024-01-01"), gun_no("2026-01-01")), (gun_no("2026-01-01"), len(C))]


def calis(ad, g, acilis=False, mal=0.0, likit=0.0):
    e, f1, f2_, tr, pz, x, tp, sl, iz, sure, sk = g
    G = E[e] & ara.FILTRE[f1] & ara.FILTRE[f2_] & TREND[tr]
    if likit:
        G = G & b2(motor.TL.rank(axis=1, pct=True) > likit)
    out = f"{ad:26s}"
    for a, b in D:
        egri, islem = sim(*FIYAT, G, X[x], ara.SKOR[sk], PIYASA[pz], 2, tp, sl, iz, sure, acilis, a, b)
        r = islem[:, 3]
        son = egri[-1] * (1 - mal / 2) ** len(r)
        out += f"| {(son ** (250 / len(egri)) - 1) * 100:.0f},{ozet(egri, 0, len(egri))[1] * 100:.0f} "
    print(out)


for ad, g in A.items():
    print("\n" + ad.upper())
    calis("temel", g)
    calis("ertesi gün açılışta", g, acilis=True)
    calis("%0.4 maliyet", g, mal=.004)
    calis("likit yarı", g, likit=.5)
    for i, ad_ in ((1, "1. filtre yok"), (2, "2. filtre yok"), (3, "hisse trendi yok"), (4, "XU100 şartı yok")):
        if g[i] != "yok":
            h = list(g); h[i] = "yok"; calis(ad_, h)
    for i, v in ((9, 10), (9, 20), (6, 6), (7, 3), (10, "hacim"), (10, "mom120")):
        h = list(g)
        if h[i] != v:
            h[i] = v; calis(f"{['','','','','','','hedef','stop','','süre','sıra'][i]}={v}", h)
