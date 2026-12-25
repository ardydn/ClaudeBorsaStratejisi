"""Yürüyen test: her yıl için strateji yalnız önceki 4 yıla bakılarak seçilir, o yıl uygulanır (2016-2026)."""
from yeni import *

YILLAR = range(2016, 2027)
for y in YILLAR:
    DONEM[f"e{y}"] = (gun_no(f"{y-4}-01-01"), gun_no(f"{y}-01-01"))
    DONEM[f"t{y}"] = (gun_no(f"{y}-01-01"), min(gun_no(f"{y+1}-01-01"), T))
rows = {y: [] for y in YILLAR}
for gi in GIRIS:
    for fi in FILTRE:
        m = maske(gi, fi)
        L = {k: liste(m, k) for k in ("piyasa_degeri", "momentum", "hacim_kati")}
        R_ = [liste(m, "rastgele", k) for k in range(3)]
        for i, ck in enumerate(CIKIS):
            for y in YILLAR:
                r = np.median([olc(l, ck, f"e{y}")[:2] for l in R_], axis=0)
                for onc, l in L.items():
                    v = olc(l, ck, f"e{y}")
                    if v[2] >= 15:
                        rows[y].append((min(v[0], r[0]) / max(-min(v[1], r[1]), 1), gi, fi, onc, i))
    print(gi, flush=True, file=sys.stderr)


def yil_getiri(gi, fi, onc, ck, y):
    lst = liste(maske(gi, fi), onc)
    t0, t1 = DONEM[f"t{y}"]
    e, _ = portfoy(*lst, c, o, h, a, cf, tb, ALT, ck[0], ck[1], ck[2], ck[3], ALTNO[ck[4]], t0, t1)
    return e


print("yıl | seçilen (en iyi 1) | o yıl % | en iyi 20'nin ortancası % | T2 % | senin % | XU100 %")
kas = {k: [] for k in ("en iyi 1", "en iyi 20", "T2", "senin", "XU100")}
for y in YILLAR:
    s = sorted(rows[y], reverse=True)
    bir = s[0]
    e1 = yil_getiri(*bir[1:4], CIKIS[bir[4]], y)
    e20 = [yil_getiri(*z[1:4], CIKIS[z[4]], y)[-1] for z in s[:20]]
    a_, b_ = DONEM[f"t{y}"]
    v = {"en iyi 1": e1[-1], "en iyi 20": np.median(e20),
         "T2": yil_getiri("sma5x20_hacim", "endeks>sma50", "momentum", (3, 1.5, 0, 20, 0), y)[-1],
         "senin": yil_getiri(*BAZ[:3], BAZ[3], y)[-1], "XU100": XU.iloc[b_ - 1] / XU.iloc[a_ - 1]}
    for k in kas:
        kas[k].append(v[k] - 1)
    print(y, "|", bir[1], bir[2], bir[3], CIKIS[bir[4]], "|", " | ".join(f"{(v[k]-1)*100:.0f}" for k in kas))
for k, z in kas.items():
    z = np.array(z)
    print(f"{k}: yıllık bileşik %{(np.prod(1+z)**(1/len(z))-1)*100:.0f} | 100bin -> {100000*np.prod(1+z):,.0f} | XU100'ü geçtiği yıl {(z > np.array(kas['XU100'])).sum()}/{len(z)} | en kötü yıl %{z.min()*100:.0f}")
