"""Seçilen filtrelerin portföy testi ve şans (plasebo) kontrolü."""
import contextlib, io, itertools
from giris import *

F = {
    "filtresiz": [],
    "A: endeks20g<0 + mum alt yarıda kapanmış": [("xu100_20g", -1, -0.0134), ("mumda_kapanis_yeri", -1, 0.476)],
    "B: zirveden %44+ düşmüş + endeks SMA50 %4.7 altı": [("zirveden_dusus_250g", -1, -0.441), ("xu100_sma50_uzaklik", -1, -0.0474)],
    "C: SMA200 %18+ altı + endeks20g<0": [("sma200_uzaklik", -1, -0.18), ("xu100_20g", -1, -0.0134)],
    "D: SMA200 %18+ altı + aynı gün 7+ sinyal": [("sma200_uzaklik", -1, -0.18), ("ayni_gun_sinyal_sayisi", 1, 6)],
}


def mat(kos):
    m = (kes(R14, 30) & (V > VA) & EV & C.shift(60).notna()).to_numpy(bool) & ~tv
    for k, y, e in kos:
        with np.errstate(invalid="ignore"):
            m &= (OZ[k] <= e) if y < 0 else (OZ[k] > e)
    return m


def listem(m, tohum=None):
    t_, j_ = np.nonzero(m)
    key = -PDG[t_, j_] if tohum is None else np.random.default_rng(tohum).random(len(t_))
    s = np.lexsort((key, t_))
    return np.searchsorted(t_[s], np.arange(T + 1)), j_[s], t_[s]


print("== portföy: iki kasa, 100 rastgele sıra ortancası (yıllık % / en büyük düşüş %), sinyal/yıl")
for ad, kos in F.items():
    m = mat(kos)
    ls = [listem(m, k) for k in range(100)]
    for cad, P in (("3ATR stop", (2.0, False, 3.0, 0.0, False)), ("stopsuz", (2.0, False, 0.0, 0.0, False))):
        out = f"{ad} | {cad}"
        for d in DONEM:
            x = olc(ls, P, d)
            s = sinyal_olc(ls[0], P, d)
            out += f" || {d}: yıl {np.median(x[:,0]):.0f} [{np.percentile(x[:,0],10):.0f};{np.percentile(x[:,0],90):.0f}] dd {np.median(x[:,1]):.0f} n {s['n']} ort {s['ort']:.1f} agir {s['agir']:.0f}"
        print(out)
    if kos:
        d = df.copy()
        q = np.ones(len(d), bool)
        for k, y, e in kos:
            q &= (d[k] <= e) if y < 0 else (d[k] > e)
        for adi, a_, b_ in (("2012-23", 2012, 2023), ("2024-26", 2024, 2026)):
            z = d[q & d.yil.between(a_, b_)]
            ay = z.groupby(TARIH[z.t].to_period("M")).faz.mean()
            print(f"    {adi}: fazla getiri aylık ort {ay.mean()*100:+.2f} t={ay.mean()/ay.std()*len(ay)**.5:.1f} (ay={len(ay)})")

# plasebo: aynı günlerde rastgele hisse 'sinyal' olsaydı, aynı arama ne kadar iyi 'filtre' bulurdu?
gercek = max(r["puan"] for r in (puanla(maske(TR, a) & maske(TR, b)) for a, b in itertools.combinations(KOSUL, 2) if KOSUL[a][0] != KOSUL[b][0]) if r and r["arti_yil"] >= 9 and r["agir"] < TR.agir.mean() * 100)
rg = np.random.default_rng(7)
M = {a: maske(TR, a).to_numpy() for a in KOSUL}
yil, faz, agir = TR.yil.to_numpy(), TR.faz.to_numpy(), TR.agir.to_numpy()
ciftler = [(a, b) for a, b in itertools.combinations(KOSUL, 2) if KOSUL[a][0] != KOSUL[b][0]]
havuz = {t: np.flatnonzero(U[t] & ~np.isnan(G[t])) for t in TR.t.unique()}
sonuc = []
for _ in range(10):
    # gün kümelenmesini korumak için: her güne ait sinyaller o günün rastgele hisseleriyle değiştirilir
    jr = np.array([rg.choice(havuz[t]) for t in TR.t])
    pf = G[TR.t, jr] - gunort[TR.t]
    pa = G[TR.t, jr] <= -0.15
    taban, en = pa.mean(), -9
    for a, b in ciftler:
        q = M[a] & M[b]
        if q.sum() < 600 or pa[q].mean() >= taban:
            continue
        v = min(pf[q & (yil <= 2017)].mean(), pf[q & (yil > 2017)].mean()) * 100
        if v > en and sum(pf[q & (yil == y)].mean() > 0 for y in np.unique(yil[q])) >= 9:
            en = v
    sonuc.append(round(float(en), 2))
print("en iyi ikilinin puanı: gerçek", round(float(gercek), 2), "| plasebo", sorted(sonuc))
