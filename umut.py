"""Kullanıcının ayarlarıyla (stopsuz; RSI: 2ATR + bandı takip; T2: 3ATR) kaç günde umut kesilmeli?"""
src = open("bbmod.py").read().split('m = maske(')[0]
exec(src)
BB_ = BB


@njit(cache=False)
def yol(ts, js, c, o, h, a, bb, tp, bbm):
    """Sınırsız tutulursa: çıkışa kadar gün, getiri (açık kalırsa son fiyat)."""
    g = np.zeros(len(ts)); s = np.zeros(len(ts), np.int64); acik = np.zeros(len(ts), np.bool_)
    for i in range(len(ts)):
        t, j = ts[i], js[i]
        acik[i] = True; son = c[t, j]
        for u in range(t + 1, c.shape[0]):
            if np.isnan(c[u, j]):
                continue
            son = c[u, j]; s[i] = u - t
            hed = c[t, j] + tp * a[t, j]
            if bbm == 2:
                hed = min(hed, bb[u, j])
            if h[u, j] >= hed:
                son = max(o[u, j], hed); acik[i] = False
                break
        g[i] = son / c[t, j] - 1
    return g, s, acik


for ad, gi, fi, onc, tp, bbm in (("RSI30", "senin", "-", "piyasa_degeri", 2, 2), ("T2", "sma5x20_hacim", "endeks>sma50", "momentum", 3, 0)):
    m = maske(gi, fi)
    t_, j_ = np.nonzero(m)
    q = (t_ >= gun_no("2012-01-01")) & (t_ < gun_no("2026-01-01"))   # 2026 işlemlerinin çoğu henüz bitmedi
    ts, js = t_[q], j_[q]
    g, s, acik = yol(ts, js, c, o, h, a, BB_, tp, bbm)
    print(f"\n===== {ad} 2012-2025, n={len(g)}")
    print("kapanış süresi (gün) ortanca", int(np.median(s)), "| %75", int(np.quantile(s, .75)), "| %90", int(np.quantile(s, .9)), "| hiç kapanmayan", round(acik.mean() * 100, 1))
    print("gün N'de hâlâ açıksa: açık oran | o anki ort zarar | N'de satmak yerine sonuna kadar beklersen kalan ort getiri % | sonunda kârla biten % | 20 gün içinde kapanan % | sonraki 20 günün ort getirisi (tüm hisse ort farkı)")
    cff = cf
    for N in (5, 10, 15, 20, 30, 40, 60, 90, 120, 250):
        sel = (s > N) & (ts + N + 20 < len(c))
        ti, ji = ts[sel], js[sel]
        simdi = cff[ti + N, ji] / c[ti, ji]
        kalan = (1 + g[sel]) / simdi - 1
        s20_ = cff[ti + N + 20, ji] / cff[ti + N, ji] - 1
        piy = np.array([np.nanmean(np.where(m_u, cff[t + N + 20] / cff[t + N] - 1, np.nan)) for t, m_u in ((t, ~np.isnan(c[t + N])) for t in ti)])
        print(f"  {N:3d} | %{sel.sum()/len(s)*100:.0f} | {np.mean(simdi-1)*100:+.0f}% | {kalan.mean()*100:+.1f} (ortanca {np.median(kalan)*100:+.1f}, kalan gün {np.median(s[sel]-N):.0f}) | {((g[sel]>0)).mean()*100:.0f} | {((s[sel]-N<=20)&~acik[sel]).mean()*100:.0f} | {s20_.mean()*100:+.1f} ({(s20_-piy).mean()*100:+.1f})")
    lst = liste(m, onc); rl = [liste(m, "rastgele", k) for k in range(30)]
    print("portföy (iki kasa) gün sınırı: rastgele sıra ortancası yıllık,düşüş")
    for sr in (5, 10, 20, 30, 40, 60, 90, 120, 250, 0):
        p = (tp, bbm, 0, 0, sr); out = f"  {sr or 'yok'!s:4s}"
        for d in D:
            r = np.median([olc2(x, p, d)[:2] for x in rl], axis=0)
            out += f"| {d} {r[0]:.0f},{r[1]:.0f} "
        print(out)
