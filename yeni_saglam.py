"""Adayların sağlamlık testi: seçimde hiç kullanılmayan 2012-19, rastgele sıra, komisyon, komşu parametreler."""
from yeni import *
DONEM["2012-19"] = (gun_no("2012-01-01"), gun_no("2020-01-01"))
ADAY = {"T1 güçlü hisse SMA20 dönüşü, SMA10 altında sat": ("gucluhisse_sma20_donus", "endeks>sma50", "hacim_kati", (0, 0, 0, 0, 10)),
        "T2 SMA5x20+hacim, 3ATR/1.5ATR/20g": ("sma5x20_hacim", "endeks>sma50", "momentum", (3, 1.5, 0, 20, 0)),
        "T3 güçlü hisse SMA20 dönüşü, 2ATR ya da 10g": ("gucluhisse_sma20_donus", "endeks>sma50", "piyasa_degeri", (2, 0, 0, 10, 0)),
        "senin": BAZ}
for ad, (gi, fi, onc, ck) in ADAY.items():
    print(ad)
    m = maske(gi, fi)
    for d in ("2012-19", "2020-23", "2024-25", "2026"):
        v = ozet(gi, fi, onc, ck, d); r = ozet(gi, fi, "rastgele", ck, d)
        e, g = portfoy(*liste(m, onc), c, o, h, a, cf, tb, ALT, ck[0], ck[1], ck[2], ck[3], ALTNO[ck[4]], *DONEM[d])
        net = ((e[-1] * (1 - .002) ** (len(g) / 2)) ** (250 / len(e)) - 1) * 100
        xu = ((XU.iloc[DONEM[d][1] - 1] / XU.iloc[DONEM[d][0] - 1]) ** (250 / len(e)) - 1) * 100
        print(f"  {d}: yıl {v[0]:.0f} dd {v[1]:.0f} işlem {v[2]:.0f} kaz {v[3]:.0f} ağır {v[4]:.0f} | komisyonlu {net:.0f} | rastgele sıra {r[0]:.0f}/{r[1]:.0f} | XU100 {xu:.0f}")
print("komşular (T1: güçlü eşik, ortalama, çıkış) 2012-19 / 2020-23 / 2024-25 / 2026 yıllık,dd")
for esik, gs, cs in itertools.product((.7, .8, .9), (10, 20, 50), (10, 20)):
    GIRIS["k"] = (rs > esik) & kes(C, sma(gs)) & (C > s200)
    print(f"  rs>{esik} sma{gs} çıkış sma{cs}:", [tuple(int(z) for z in ozet("k", "endeks>sma50", "hacim_kati", (0, 0, 0, 0, cs), d)[:2]) for d in ("2012-19", "2020-23", "2024-25", "2026")])
