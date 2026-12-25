"""T2: VWMA ile SMA karşılaştırması ve az sinyal / az stop için süzgeç ikilileri (seçim 2012-23)."""
exec(open("fake.py").read().split('print("süzgeç')[0])
import itertools
P = (3, False, 1.5, 0, 20)


def vwma(n):
    return (C * V).rolling(n).sum() / V.rolling(n).sum()


ortak = EV & FILTRE["endeks>sma50"] & (V > VA)


def rapor(ad, m, P=P):
    m = b2(m) & ~tv
    lst = liste(m, "momentum"); rl = [liste(m, "rastgele", k) for k in range(20)]
    t_, j_ = np.nonzero(m); out = f"{ad:30s}"
    for d in D:
        a_, b_ = DONEM[d]; q = (t_ >= a_) & (t_ < b_)
        g, s = tek(t_[q], j_[q], c, o, h, a, tb)
        v = olc2(lst, P, d); r = np.median([olc2(x, P, d)[0] for x in rl])
        out += f"| n{int(q.sum()/((b_-a_)/250))} stop{s.mean()*100:.0f} {v[0]:.0f},{v[1]:.0f} ({r:.0f}) "
    print(out)


print("== SMA / VWMA")
rapor("SMA5/20 (T2)", ortak & kes(sma(5), s20))
for f, s in ((5, 20), (3, 20), (8, 20), (5, 15), (5, 30), (10, 30)):
    rapor(f"VWMA{f}/{s}", ortak & kes(vwma(f), vwma(s)))
rapor("VWMA5 x SMA20", ortak & kes(vwma(5), s20))
rapor("SMA5 x VWMA20", ortak & kes(sma(5), vwma(20)))

# süzgeç ikilileri: işlem başına stop oranı
base = GIRIS["sma5x20_hacim"] & EV & FILTRE["endeks>sma50"]
ek = {k: v for k, v in SUZ.items() if not k.startswith("T2") and "teyit" not in k and "+" not in k}
ek.update({"oynaklık düşük (ATR<%4)": base & (ATR / C < .04), "oynaklık düşük (ATR<%3)": base & (ATR / C < .03),
           "zirveye yakın (<%10)": base & (C > .9 * H.rolling(250, min_periods=60).max()),
           "likit yarı": base & FILTRE["likit_yarisi"], "endeks SMA200 üstü": base & gunluk(x > x.rolling(200).mean()),
           "sinyal günü < %5": base & (R < .05), "sinyal günü > %3": base & (R > .03)})
T_, J_ = np.nonzero(b2(base) & ~tv)
g, s = tek(T_, J_, c, o, h, a, tb)
egit = (T_ >= DONEM["2012-19"][0]) & (T_ < DONEM["2020-23"][1])
kon = T_ >= DONEM["2024-25"][0]
M = {k: b2(v)[T_, J_] for k, v in ek.items()}
sonuc = []
for k1, k2 in itertools.combinations(M, 2):
    q = M[k1] & M[k2]
    if (q & egit).sum() >= 400:
        sonuc.append((s[q & egit].mean(), k1, k2, q))
sonuc.sort(key=lambda z: z[0])
print(f"\n== ikili süzgeç: {len(sonuc)} deneme | süzgeçsiz stop oranı 2012-23 %{s[egit].mean()*100:.0f}, 2024-26 %{s[kon].mean()*100:.0f}")
for v, k1, k2, q in sonuc[:5]:
    print(f"{k1} + {k2}: 2012-23 stop {v*100:.0f} ort {g[q&egit].mean()*100:+.1f} | 2024-26 stop {s[q&kon].mean()*100:.0f} ort {g[q&kon].mean()*100:+.1f} (n={int((q&kon).sum())})")
for v, k1, k2, q in sonuc[:2]:
    rapor("en iyi ikili", ek[k1] & ek[k2])

print("\n== stop genişliği (SMA T2)")
for sk in (1.5, 2.0, 2.5, 3.0):
    m = b2(base) & ~tv; lst = liste(m, "momentum")
    print(sk, " | ".join(f"kaz{olc2(lst,(3,False,sk,0,20),d)[2]:.0f} {olc2(lst,(3,False,sk,0,20),d)[0]:.0f},{olc2(lst,(3,False,sk,0,20),d)[1]:.0f}" for d in D))
