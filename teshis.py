"""Yalnız adı geçen 5 hisse elenir. ATR stop taraması ve düşük getirinin teşhisi."""
from ayar import *

HARIC = ["QNBTR", "QNBFK", "KENT", "KLNMA", "ISBTR"]
EV = C.notna() & ~pd.Series(C.columns.isin(HARIC), index=C.columns)
ls = [liste(30, 1.0, EV)] + [liste(30, 1.0, EV, k) for k in range(100)]
_, js, ts = ls[0]
print("sinyal", len(ts))
print("\n== ATR stop taraması (hedef 2/3/4 ATR)")
for tp in (2.0, 3.0, 4.0):
    for sk in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 0.0):
        sat = f"tp{tp:g} stop{sk:g}ATR"
        for d in DONEM:
            p = (tp, False, sk, 0.0, False)
            s = sinyal_olc(ls[0], p, d)
            x = olc(ls, p, d)
            sat += f" | {d}: ort {s['ort']:.2f} kaz {s['kazanan']:.0f} agir {s['agir']:.0f} pd {x[0,0]:.0f} ras {np.median(x[1:,0]):.0f} dd {np.median(x[1:,1]):.0f}"
        print(sat)

print("\n== teşhis (2ATR/3ATR, 2012-23)")
t0, t1 = DONEM["2012-23"]
m = (ts >= t0) & (ts < t1)
P = (2.0, False, 3.0, 0.0, False)


def calis(ts_, js_):
    g, s, _ = tekil(ts_, js_, c, o, h, a, bb, tb, r70, cf, *P)
    xu = XU.to_numpy()
    ix = xu[(ts_ + s).astype(int)] / xu[ts_] - 1
    return g, s, ix


g, s, ix = calis(ts[m], js[m])
for ad, q in (("kazanan", g > 0), ("kaybeden", g <= 0)):
    print(ad, round(q.mean() * 100), "% ort", round(g[q].mean() * 100, 1), "gun", round(s[q].mean()))
print("ort", round(g.mean() * 100, 2), "log ort", round(np.log1p(g).mean() * 100, 2), "gun", round(s.mean()), "max gun", s.max(),
      "| ayni sürede XU100", round(ix.mean() * 100, 2))
# rastgele giriş: aynı gün, aynı sayıda, sinyalsiz rastgele hisse, aynı çıkış
uygun = (EV & ~TAVAN & C.shift(60).notna()).to_numpy(bool)
rg = np.random.default_rng(1)
ort, lg = [], []
for _ in range(20):
    jr = np.array([rg.choice(np.flatnonzero(uygun[t])) for t in ts[m]])
    gr = calis(ts[m], jr)[0]
    ort.append(gr.mean() * 100)
    lg.append(np.log1p(gr).mean() * 100)
print("rastgele giriş ort", round(np.mean(ort), 2), "log", round(np.mean(lg), 2))
print("yıl | portföy (pd) | portföy (rastgele sıra, ortanca) | XU100 | sinyal ort")
for y in range(2012, 2027):
    DONEM["y"] = (gun_no(f"{y}-01-01"), gun_no(f"{y+1}-01-01"))
    x = olc(ls[:41], P, "y")
    a_, b_ = DONEM["y"]
    mm = (ts >= a_) & (ts < b_)
    print(y, round(x[0, 2]), round(np.median(x[1:, 2])), round((XU.iloc[b_ - 1] / XU.iloc[a_ - 1] - 1) * 100),
          round(calis(ts[mm], js[mm])[0].mean() * 100, 1))
print("en kötü 8:", [(SEMBOL[js[m][i]], str(TARIH[ts[m][i]].date()), round(g[i] * 100), int(s[i])) for i in np.argsort(g)[:8]])
