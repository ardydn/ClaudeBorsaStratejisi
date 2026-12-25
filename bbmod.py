"""RSI30+hacim, stopsuz, 2ATR: Bollinger hedefi alışın altına inince ne olsun?"""
src = open("t2_cikis.py").read().split("STOP = [")[0]
src = src.replace("if bbm and bb[t, j] > alis[k]:\n                hed = min(hed, bb[t, j])",
                  "if (bbm == 1 and bb[t, j] > alis[k]) or bbm == 2:\n                hed = min(hed, bb[t, j])\n            elif bbm == 3:\n                hed = min(hed, max(bb[t, j], alis[k]))")
assert "bbm == 3" in src
exec(src)
m = maske("senin", "-"); lst = liste(m, "piyasa_degeri"); rl = [liste(m, "rastgele", k) for k in range(30)]
for ad, md in (("Bollinger kapalı", 0), ("yalnız alış üstündeyken (şimdiki)", 1), ("her zaman takip et (zararına satar)", 2), ("en düşük alış fiyatı (başabaş)", 3)):
    out = f"{ad:38s}"
    for d in D:
        v = olc2(lst, (2, md, 0, 0, 0), d); r = np.median([olc2(x, (2, md, 0, 0, 0), d) for x in rl], axis=0)
        out += f"| r {r[0]:.0f},{r[1]:.0f} kaz{r[2]:.0f} "
    print(out)
