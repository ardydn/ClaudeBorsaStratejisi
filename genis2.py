"""Yeni adayın (T4) sağlamlık testi."""
exec(open("genis.py").read().split("asama = sys.argv[1]")[0])
from ara import *

T4 = ["sma_kesisim5_20", "zirveye_yakin", "yok", "sma50", "xu50", "sma5", 6, 1.5, 2, 15, "hacim"]
g = tuple(GEN[i].index(v) for i, v in enumerate(T4))
D = [("2012-15", "2012-01-01", "2016-01-01"), ("2016-19", "2016-01-01", "2020-01-01"), ("2020-23", "2020-01-01", "2024-01-01"),
     ("2024-25", "2024-01-01", "2026-01-01"), ("2026", "2026-01-01", None)]
D = [(n, gun_no(a), gun_no(b) if b else len(C)) for n, a, b in D]


def calis(ad, gen=g, acilis=False, mal=0.0, skor=None, K=2, pr=False):
    out = f"{ad:34s}"
    for n, a, b in D:
        if skor is None:
            egri, islem = kos(gen, K=K, acilis=acilis, t0=a, t1=b)
            sonuc = [(egri, islem)]
        else:
            sonuc = []
            for k in range(20):
                SKOR["r"] = f2(pd.DataFrame(np.random.default_rng(k).random(C.shape), index=C.index, columns=C.columns))
                e, f1, f2_, tr, pz, x, tp, sl, iz, sure, sk = [GEN[i][v] for i, v in enumerate(gen)]
                sonuc.append(sim(*FIYAT, E[e] & FILTRE[f1] & FILTRE[f2_] & TREND[tr], X[x], SKOR["r"], PIYASA[pz], K, tp, sl, iz, sure, acilis, a, b))
        m = []
        for egri, islem in sonuc:
            r = islem[:, 3]
            son = egri[-1] * (1 - mal / K) ** len(r)
            cagr = (son ** (250 / len(egri)) - 1) * 100
            m.append((cagr, ozet(egri, 0, len(egri))[1] * 100, len(r) / (len(egri) / 250), (r > mal).mean() * 100, (r <= -.15).mean() * 100))
        v = np.median(m, axis=0)
        out += f"| {n}: {v[0]:.0f},{v[1]:.0f}" + (f" n{v[2]:.0f} k{v[3]:.0f} a{v[4]:.0f}" if pr else "")
    print(out)


calis("T4", pr=True)
TUM_ = E["sma_kesisim5_20"].copy()
for ad_, q_ in (("yalnız likit yarı", 0.5), ("yalnız en likit %25", 0.75)):
    E["sma_kesisim5_20"] = TUM_ & b2(motor.TL.rank(axis=1, pct=True) > q_)
    calis(ad_)
E["sma_kesisim5_20"] = TUM_
if "likit" in sys.argv: sys.exit()
calis("T4 ertesi gün açılışta", acilis=True)
calis("T4 işlem başı %0.4 maliyet", mal=.004)
calis("T4 ertesi açılış + %0.4", acilis=True, mal=.004)
calis("T4 rastgele sıra", skor=1)
calis("T4 rastgele + ertesi açılış + %0.4", skor=1, acilis=True, mal=.004)
calis("T4 4 kasa", K=4)
for ad, i, v in (("zirve şartsız", 1, "yok"), ("endeks şartsız", 4, "yok"), ("sma50 şartsız", 3, "yok"), ("hedefsiz", 6, 0), ("stopsuz", 7, 0),
                 ("izleyen stopsuz", 8, 0), ("SMA5 altı satış yok", 5, "yok"), ("süre 30", 9, 30), ("süresiz", 9, 0), ("kesişim 5/15 yok, 10/30", 0, "sma_kesisim10_30")):
    gg = list(g)
    gg[i] = GEN[i].index(v)
    calis(ad, tuple(gg))
j = [(n, a, b) for n, a, b in D]
for n, a, b in j:
    print("XU100", n, round(((XU.iloc[b - 1] / XU.iloc[a - 1]) ** (250 / (b - a)) - 1) * 100), end="; ")
