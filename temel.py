"""RSI30+hacim: bilanço (yıllık, bir sonraki yılın Nisan'ından itibaren bilinir) ve sektör süzgeçleri."""
exec(open("para.py").read().split("base = hazirla")[0])

d_ = pd.read_csv("data/bilanco.csv.gz")


def kalem(adlar):
    x = d_[d_.kalem.isin(adlar)].drop_duplicates(["sembol", "yil"])
    return x.pivot(index="yil", columns="sembol", values="deger").reindex(index=range(2005, 2027), columns=C.columns).astype(float)


kar = kalem(["Dönem Net Kar/Zararı", "DÖNEM KARI (ZARARI)", "23.1 Grubun Karı/Zararı"])
oz = kalem(["Ana Ortaklığa Ait Özkaynaklar", "Özkaynaklar"])
bilinen = np.where(TARIH.month >= 4, TARIH.year - 1, TARIH.year - 2)


def gunluge(t):
    return pd.DataFrame(t.loc[bilinen].to_numpy(), index=TARIH, columns=C.columns)


K0, K1, K2, OZ = gunluge(kar), gunluge(kar.shift(1)), gunluge(kar.shift(2)), gunluge(oz)
roe = K0 / OZ.where(OZ > 0)
pddd = PD_ / OZ.where(OZ > 0)

sek = pd.read_csv("data/sektor.csv").set_index("sembol").sektor.reindex(C.columns).fillna("?")
r60 = (CF / CF.shift(60) - 1)
sek60 = r60.T.groupby(sek).mean().T                      # eşit ağırlıklı sektör getirisi
sira = sek60.rank(axis=1, pct=True)
S_SIRA = sira[sek.to_numpy()].set_axis(C.columns, axis=1)
S_GETIRI = sek60[sek.to_numpy()].set_axis(C.columns, axis=1)

base = kes(R14, 30) & (V > VA)
SUZ = {
    "süzgeçsiz": base,
    "zarar eden şirketi ele": base & ~(K0 < 0),
    "yalnız kârlı şirket": base & (K0 > 0),
    "3 yıl üst üste kârlı": base & (K0 > 0) & (K1 > 0) & (K2 > 0),
    "kârı büyüyen": base & (K0 > K1) & (K0 > 0),
    "özkaynak kârlılığı > %15": base & (roe > .15),
    "özkaynak kârlılığı > %30": base & (roe > .30),
    "PD/DD < 2": base & (pddd < 2),
    "PD/DD < 1": base & (pddd < 1),
    "sektörü güçlü (üst yarı)": base & (S_SIRA > .5),
    "sektörü zayıf (alt yarı)": base & (S_SIRA <= .5),
    "sektörü 60 günde artıda": base & (S_GETIRI > 0),
    "sektörü 60 günde ekside": base & (S_GETIRI <= 0),
}
P = (2.0, False, 3.0, 0.0, False)
print("süzgeç | dönem: işlem başı %, -%15'ten kötü %, portföy yıllık,düşüş (rastgele sıra ortancası)")
import ayar
for ad, m in SUZ.items():
    L_ = hazirla(m)
    mm = b2(m & EV) & ~tv
    t_, j_ = np.nonzero(mm)
    out = f"{ad:28s}"
    for dn in D:
        a_, b_ = DONEM[dn]
        q = (t_ >= a_) & (t_ < b_)
        g = ayar.tekil(t_[q], j_[q], c, o, h, a, ayar.bb, tb, ayar.r70, cf, *P)[0]
        def olc3(l):
            e, n, kz = port(2, *l, c, o, h, a, cf, tb, 2.0, 3.0, 1, 0.0, a_, b_)
            return ((e[-1] ** (250 / len(e)) - 1) * 100, (e / np.maximum.accumulate(np.maximum(e, 1)) - 1).min() * 100)
        r = np.median([olc3(l) for l in L_[1]], axis=0)
        out += f"| n{int(q.sum())} {g.mean()*100:+.1f} a{(g<=-.15).mean()*100:.0f} {r[0]:.0f},{r[1]:.0f} "
    print(out)
