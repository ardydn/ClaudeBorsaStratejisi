"""Stopsuz: RSI30+hacim ve T2; gün sınırı taraması (stoplu T2 için de)."""
exec(open("t2_cikis.py").read().split("STOP = [")[0])
for ad, a_, b_ in (("2016-19", "2016", "2020"),):
    DONEM[ad] = (gun_no(f"{a_}-01-01"), gun_no(f"{b_}-01-01"))
D = ("2012-19", "2016-19", "2020-23", "2024-25", "2026")


def calis(ad, gi, fi, onc, tp, bbm, sk, gunler):
    m = maske(gi, fi)
    lst = liste(m, onc); rl = [liste(m, "rastgele", k) for k in range(30)]
    print(ad)
    for sr in gunler:
        p = (tp, bbm, sk, 0, sr); out = f"  gün {sr if sr else 'sınırsız'!s:8s}"
        for d in D:
            v = olc2(lst, p, d); r = np.median([olc2(x, p, d)[:2] for x in rl], axis=0)
            out += f"| {v[0]:.0f},{v[1]:.0f} (r {r[0]:.0f},{r[1]:.0f}) "
        print(out)


G = (10, 20, 30, 40, 60, 120, 0)
calis("RSI30 stopsuz, 2ATR", "senin", "-", "piyasa_degeri", 2, False, 0, G)
calis("RSI30 stopsuz, min(2ATR,BB)", "senin", "-", "piyasa_degeri", 2, True, 0, G)
calis("T2 stopsuz, 3ATR", "sma5x20_hacim", "endeks>sma50", "momentum", 3, False, 0, G)
calis("T2 stop1.5ATR, 3ATR", "sma5x20_hacim", "endeks>sma50", "momentum", 3, False, 1.5, (5, 10, 15, 20, 25, 30, 40, 60, 0))
