"""T2'de sahte al sinyallerini azaltacak süzgeçler. Çıkış sabit: 3ATR hedef, 1.5ATR stop, 20 gün."""
exec(open("t2_cikis.py").read().split("STOP = [")[0])


@njit(cache=False)
def tek(ts, js, c, o, h, a, tb):
    g = np.zeros(len(ts)); s = np.zeros(len(ts), np.bool_)
    for i in range(len(ts)):
        t, j = ts[i], js[i]
        p = c[t, j]
        for u in range(t + 1, c.shape[0]):
            if np.isnan(c[u, j]):
                continue
            p = c[u, j]
            if h[u, j] >= c[t, j] + 3 * a[t, j]:
                p = max(o[u, j], c[t, j] + 3 * a[t, j]); break
            if not tb[u, j]:
                if p <= c[t, j] - 1.5 * a[t, j]:
                    s[i] = True; break
                if u - t >= 20:
                    break
        g[i] = p / c[t, j] - 1
    return g, s


from motor import L  # t2_cikis "L" adını liste için kullanıyor
base = GIRIS["sma5x20_hacim"] & EV & FILTRE["endeks>sma50"]
yer = (C - L) / (H - L).replace(0, np.nan)
yukselis = (C - L.rolling(10).min()) / ATR
SUZ = {
    "T2 (süzgeçsiz)": base,
    "yeşil mum (kapanış>açılış)": base & (C > O),
    "kapanış mumun üst yarısında": base & (yer > .5),
    "gün artıda kapanmış": base & (R > 0),
    "SMA20 yukarı eğimli": base & (s20 > s20.shift(3)),
    "hisse SMA200 üstünde": base & (C > s200),
    "hisse SMA50 üstünde": base & (C > s50),
    "güçlü hacim (VA x1.5)": base & (VK > 1.5),
    "güçlü hacim (VA x2)": base & (VK > 2),
    "dipten fazla uzaklaşmamış (<3 ATR)": base & (yukselis < 3),
    "dipten fazla uzaklaşmamış (<4 ATR)": base & (yukselis < 4),
    "güçlü hisse (ilk %30)": base & (rs > .7),
    "RSI 50-70 arası": base & (R14 > 50) & (R14 < 70),
    "ertesi gün teyit: kapanış > sinyal kapanışı": base.shift(1, fill_value=False) & (C > C.shift()),
    "ertesi gün teyit: kapanış > sinyal tepesi": base.shift(1, fill_value=False) & (C > H.shift()),
    "yeşil mum + SMA20 yukarı": base & (C > O) & (s20 > s20.shift(3)),
}
print("süzgeç | dönem: stopa giden %, işlem başı %, portföy yıllık,düşüş (rastgele sıra yıllık)")
for ad, m in SUZ.items():
    m = b2(m) & ~tv
    lst = liste(m, "momentum")
    rl = [liste(m, "rastgele", k) for k in range(20)]
    t_, j_ = np.nonzero(m)
    out = f"{ad:44s}"
    for d in D:
        a_, b_ = DONEM[d]
        q = (t_ >= a_) & (t_ < b_)
        g, s = tek(t_[q], j_[q], c, o, h, a, tb)
        v = olc2(lst, (3, False, 1.5, 0, 20), d)
        r = np.median([olc2(x, (3, False, 1.5, 0, 20), d)[0] for x in rl])
        out += f"| {s.mean()*100:.0f} {g.mean()*100:+.1f} {v[0]:.0f},{v[1]:.0f} ({r:.0f}) "
    print(out)
