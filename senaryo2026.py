"""2026 senaryosu: 100.000 TL iki ayrı kasa; temiz evren; öncelik piyasa değeri. Eski ve yeni çıkış."""
from ayar import *

_, js, ts = liste(30, 1.0, TEMIZ)
a0 = gun_no("2026-01-01")


def senaryo(p, haber, ek=0.0):
    nakit, poz, ay, yatan, isl = [50000.0, 50000.0], [None, None], 1, 100000.0, []
    for t in range(a0, T):
        if TARIH[t].month != ay:
            ay = TARIH[t].month
            nakit = [n + ek / 2 for n in nakit]
            yatan += ek
        cikan = set()
        for k in (0, 1):
            if poz[k] and poz[k][1] == t:
                nakit[k] += poz[k][2]
                cikan.add(poz[k][0])
                poz[k] = None
        for j in js[ts == t]:
            bos = [k for k in (0, 1) if poz[k] is None]
            if not bos:
                break
            if j in cikan or any(q and q[0] == j for q in poz):
                continue
            u, fiy = cikis(t, j, c, o, h, a, bb, tb, r70, *p)
            r = (fiy if u >= 0 else cf[-1, j]) / c[t, j] - 1
            dip = np.nanmin(l[t + 1:(u if u >= 0 else T - 1) + 1, j], initial=c[t, j]) / c[t, j] - 1
            if haber and min(r, dip) <= -0.20:
                continue
            k = bos[0]
            poz[k] = (j, u, nakit[k] * (1 + r))
            isl.append((k + 1, SEMBOL[j], TARIH[t], TARIH[u] if u >= 0 else None, r, nakit[k] * r))
            nakit[k] = 0.0
    return sum(nakit[k] + (poz[k][2] if poz[k] else 0) for k in (0, 1)), yatan, isl


YENI = (2.0, False, 0.0, 0.05, False)
ESKI = (2.0, False, 3.0, 0.0, False)
if __name__ == "__main__":
    tl = lambda v: f"{v:,.0f}".replace(",", ".")
    s = ["# 2026 RSI30 raporu (01.01 - 24.12.2026)", "",
         "100.000 TL, iki ayrı 50.000 TL'lik kasa. Giriş: RSI 30 yukarı kesişim + aynı mumda hacim > VA20 (renk önemsiz), kapanıştan.",
         "Elenen garip grafikler: fiilî dolaşım < %7 veya 60 günlük TL hacmi en alt %20. Aynı gün çok sinyalde piyasa değeri en büyük olan.",
         "Komisyon, temettü, nakit faizi yok."]
    for p, ad in ((YENI, "2 ATR kâr al / %5 zarar kes (kapanış)"), (ESKI, "2 ATR kâr al / 3 ATR zarar kes (eski)")):
        for haber in (False, True):
            v, _, isl = senaryo(p, haber)
            v2, yatan, _ = senaryo(p, haber, 50000.0)
            baslik = ad + (" + kusursuz haber filtresi" if haber else "")
            print(baslik, tl(v), tl(v2), len(isl), sum(i[4] > 0 for i in isl))
            s += ["", f"## {baslik}", f"Sonuç: {tl(v)} TL. Ayda +50.000 TL ile: {tl(v2)} TL (yatırılan {tl(yatan)} TL).", "",
                  "| Kasa | Hisse | Alış | Satış | Getiri | TL |", "|---|---|---|---|---|---|"]
            for k, h_, g, c_, r_, kz in isl:
                s.append(f"| {k} | {h_} | {g:%d.%m} | {c_.strftime('%d.%m') if c_ is not None else 'açık'} | {r_ * 100:+.1f}% | {tl(kz)} |")
    open("RAPOR_2026.md", "w").write("\n".join(s) + "\n")
    elenen = sorted(f[f < 7].index)
    print("dolasim<7:", elenen)
    son = C.iloc[-1].notna()
    print("temiz / toplam son gun:", int(TEMIZ.iloc[-1].sum()), int(son.sum()))
    for h_ in ["ARCLK", "AYGAZ", "DOAS", "OTKAR", "TTRAK", "QNBTR", "KENT", "KLNMA", "ISBTR", "QNBFK"]:
        print(h_, bool(TEMIZ[h_].iloc[-1]), end="; ")
